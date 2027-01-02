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

import casework  # noqa: E402
import charts  # noqa: E402
import client  # noqa: E402


def _make_drift_payload(
    *,
    ap_before: float = 0.88,
    ap_from: float = 0.25,
    psi_local_before: float = 0.18,
    psi_local_from: float = 0.17,
    psi_agg_before: float = 0.50,
    psi_agg_from: float = 0.52,
    drift_step: int = 43,
) -> dict[str, Any]:
    return {
        "drift_step": drift_step,
        "steps": [
            {
                "time_step": 35,
                "transactions": 1200,
                "illicit": 80,
                "average_precision": ap_before,
                "f1": 0.82,
                "psi_local": psi_local_before,
                "psi_aggregated": psi_agg_before,
            },
            {
                "time_step": 42,
                "transactions": 1000,
                "illicit": 50,
                "average_precision": ap_before,
                "f1": 0.78,
                "psi_local": psi_local_before,
                "psi_aggregated": psi_agg_before,
            },
            {
                "time_step": 43,
                "transactions": 900,
                "illicit": 15,
                "average_precision": ap_from,
                "f1": 0.20,
                "psi_local": psi_local_from,
                "psi_aggregated": psi_agg_from,
            },
            {
                "time_step": 44,
                "transactions": 850,
                "illicit": 0,
                "average_precision": None,
                "f1": None,
                "psi_local": psi_local_from,
                "psi_aggregated": psi_agg_from,
            },
        ],
    }


def _make_13_comparisons() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx in range(1, 14):
        for period in ("all", "before_43", "from_43"):
            for metric in ("average_precision", "f1"):
                contains_zero = idx % 2 == 0
                rows.append(
                    {
                        "name": f"Phép so sánh {idx}",
                        "a": "E05",
                        "b": "E07",
                        "period": period,
                        "metric": metric,
                        "difference": 0.01 if contains_zero else 0.05,
                        "low": -0.02 if contains_zero else 0.02,
                        "high": 0.04 if contains_zero else 0.08,
                    }
                )
    return rows


class FakeFinGuardClient:
    """In-memory API client matching the week 6 API contract."""

    base_url = "http://fake-api:8000"

    def __init__(self, drift_payload: dict[str, Any] | None = None) -> None:
        self.drift_calls = 0
        self._drift_payload = drift_payload or _make_drift_payload()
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
            42: {
                "time_step": 42,
                "transactions": 5507,
                "edges": 6100,
                "alerts": 2,
                "labels": {"illicit": 50, "licit": 4000, "unknown": 1457},
            },
            43: {
                "time_step": 43,
                "transactions": 900,
                "edges": 1000,
                "alerts": 1,
                "labels": {"illicit": 15, "licit": 700, "unknown": 185},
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
            42: [
                {"tx_id": 4201, "score": 0.92, "label": "illicit"},
                {"tx_id": 4202, "score": 0.78, "label": "licit"},
            ],
            43: [
                {"tx_id": 4301, "score": 0.61, "label": "illicit"},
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
                    "run": "E05T",
                    "val": {"average_precision": {"mean": 0.89, "std": 0.01}},
                    "test": {"average_precision": {"mean": 0.80, "std": 0.01}},
                },
                {
                    "run": "E03H/holdout",
                    "val": {"average_precision": {"mean": 0.82, "std": 0.01}},
                    "test": {"average_precision": {"mean": 0.75, "std": 0.01}},
                },
                {
                    "run": "E07",
                    "val": {"average_precision": {"mean": 0.81, "std": 0.02}},
                    "test": {"average_precision": {"mean": 0.74, "std": 0.03}},
                },
            ],
            "comparisons": _make_13_comparisons(),
        }

    def drift(self) -> dict[str, Any]:
        self.drift_calls += 1
        return self._drift_payload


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
        return httpx.Response(404, json={"detail": "Not found"})

    monkeypatch.setenv("FINGUARD_API_URL", "http://example-api:9000/")
    with client.FinGuardClient(transport=httpx.MockTransport(handler)) as api:
        assert api.base_url == "http://example-api:9000"
        assert api.health()["model"] == "E05"
        assert api.transaction_graph(1001, hops=2, limit=50)["center"] == 1001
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


def test_run_label_mapping_and_unknown_code() -> None:
    assert charts.format_run_label("E05") == "XGBoost · local (E05)"
    assert charts.format_run_label("E05T") == "XGBoost · local, có time_step (E05T)"
    assert (
        charts.format_run_label("E15/in_sample")
        == "Random Forest + GCN · local, học chung nhãn (E15/in_sample)"
    )
    assert (
        charts.format_run_label("E15/holdout")
        == "Random Forest + GCN · local, tách time step (E15/holdout)"
    )
    assert (
        charts.format_run_label("E03H/holdout")
        == "Random Forest (bước 21–29) · local, tách time step (E03H/holdout)"
    )
    assert charts.format_run_label("UNKNOWN_99") == "UNKNOWN_99"
    assert charts.format_int(5507) == "5\u202f507"


def test_evaluation_ap_hides_auxiliary_by_default_sorts_and_handles_unknown() -> None:
    eval_data = {
        "runs": [
            {
                "run": "E07",
                "val": {"average_precision": {"mean": 0.70, "std": 0.02}},
                "test": {"average_precision": {"mean": 0.60, "std": 0.02}},
            },
            {
                "run": "E05",
                "val": {"average_precision": {"mean": 0.88, "std": 0.01}},
                "test": {"average_precision": {"mean": 0.77, "std": 0.01}},
            },
            {
                "run": "E05T",
                "val": {"average_precision": {"mean": 0.90, "std": 0.01}},
                "test": {"average_precision": {"mean": 0.79, "std": 0.01}},
            },
            {
                "run": "E03H/holdout",
                "val": {"average_precision": {"mean": 0.80, "std": 0.01}},
                "test": {"average_precision": {"mean": 0.75, "std": 0.01}},
            },
            {
                "run": "E04H/holdout",
                "val": {"average_precision": {"mean": 0.81, "std": 0.01}},
                "test": {"average_precision": {"mean": 0.76, "std": 0.01}},
            },
            {
                "run": "CUSTOM_X",
                "val": {"average_precision": {"mean": 0.50, "std": 0.01}},
                "test": {"average_precision": {"mean": 0.45, "std": 0.01}},
            },
        ]
    }

    fig_default = charts.build_evaluation_ap_figure(eval_data, selected_run="E05")
    val_trace = next(t for t in fig_default.data if "Validation" in t.name)
    test_trace = next(t for t in fig_default.data if "Test" in t.name)

    # Auxiliary runs (T, E03H, E04H) are hidden by default; unknown code stays intact.
    y_labels = list(test_trace.y)
    assert len(y_labels) == 3
    assert all("E05T" not in lbl and "E03H" not in lbl and "E04H" not in lbl for lbl in y_labels)
    assert "CUSTOM_X" in y_labels
    # Sorted by test AP ascending so highest test AP (E05) sits at the top (last item).
    assert y_labels[-1] == "★ XGBoost · local (E05)"
    # Error bar colors match dot colors instead of default black.
    assert val_trace.error_x.color == charts.COLOR_BLUE
    assert test_trace.error_x.color == charts.COLOR_GREEN

    fig_all = charts.build_evaluation_ap_figure(
        eval_data, selected_run="E05", include_auxiliary=True
    )
    test_trace_all = next(t for t in fig_all.data if "Test" in t.name)
    assert len(test_trace_all.y) == 6
    assert any("★ XGBoost · local (E05)" == lbl for lbl in test_trace_all.y)


def test_comparisons_shows_13_rows_per_period_and_hollow_dots_when_ci_contains_zero() -> None:
    comparisons = _make_13_comparisons()
    fig = charts.build_comparisons_figure(
        comparisons, metric="average_precision", period="all"
    )

    all_y = [label for trace in fig.data for label in trace.y]
    assert len(all_y) == 13
    assert len(set(all_y)) == 13
    # Row labels contain only the comparison name; model codes live in hovertext.
    assert all("E05" not in label and "E07" not in label for label in all_y)
    assert any("E05" in txt and "E07" in txt for t in fig.data for txt in t.hovertext)

    # Significant CIs use solid circles; CIs containing 0 use hollow open circles.
    solid_trace = next(t for t in fig.data if t.marker.symbol == "circle")
    hollow_trace = next(t for t in fig.data if t.marker.symbol == "circle-open")
    assert len(solid_trace.y) == 7
    assert len(hollow_trace.y) == 6
    assert fig.layout.height == 40 * 13 + 120
    assert any(s.x0 == 0 for s in fig.layout.shapes)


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

    assert sum(len(t.x) for t in node_traces) == 4
    assert sum(1 for v in edge_trace.x if v is None) == 4
    assert len(fig.layout.annotations) == 4
    assert fig.layout.annotations[0].arrowcolor == charts.COLOR_ARROW
    assert fig.layout.annotations[0].arrowwidth >= 2.0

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
    test_trace = next(t for t in eval_fig.data if "Test" in t.name)
    assert test_trace.x[0] is None
    assert test_trace.y[0] == "★ XGBoost · local (E05)"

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
        period="all",
    )
    assert comp_fig.data[0].x[0] is None
    assert any(s.x0 == 0 for s in comp_fig.layout.shapes)


def test_summarize_drift_psi_conclusion_condition() -> None:
    silent = charts.summarize_drift(
        _make_drift_payload(
            ap_before=0.88,
            ap_from=0.25,
            psi_local_before=0.18,
            psi_local_from=0.17,
            psi_agg_before=0.50,
            psi_agg_from=0.80,
        )
    )
    assert silent["psi_insufficient"] is True
    assert silent["psi_local_before"] == pytest.approx(0.18)
    assert silent["psi_local_from"] == pytest.approx(0.17)

    psi_jumped = charts.summarize_drift(
        _make_drift_payload(
            ap_before=0.88,
            ap_from=0.25,
            psi_local_before=0.18,
            psi_local_from=0.35,
            psi_agg_before=0.50,
            psi_agg_from=0.50,
        )
    )
    assert psi_jumped["psi_insufficient"] is False

    ap_stable = charts.summarize_drift(
        _make_drift_payload(
            ap_before=0.88,
            ap_from=0.70,
            psi_local_before=0.18,
            psi_local_from=0.17,
        )
    )
    assert ap_stable["psi_insufficient"] is False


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
    at.checkbox(key="show_auxiliary_runs").set_value(True).run()
    assert not at.exception
    at.radio(key="comparison_metric").set_value("f1").run()
    assert not at.exception
    at.radio(key="comparison_period").set_value("from_43").run()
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


def test_app_replay_metrics_format_and_drift_warning_threshold() -> None:
    fake = FakeFinGuardClient()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = fake
    at.run()
    assert not at.exception

    metrics_35 = {m.label: m.value for m in at.metric}
    assert metrics_35["Số giao dịch"] == "1\u202f200"
    assert metrics_35["Số cảnh báo"] == "3"
    assert metrics_35["Cảnh báo đúng (illicit)"] == "1 / 80"
    assert metrics_35["Cảnh báo sai (licit)"] == "1"
    assert metrics_35["Chưa có nhãn (unknown)"] == "1"
    assert len(at.warning) == 0

    # Step 42 (< drift_step 43): no drift warning; narrow space formatting for 5 507.
    at.slider(key="time_step").set_value(42).run()
    assert not at.exception
    metrics_42 = {m.label: m.value for m in at.metric}
    assert metrics_42["Số giao dịch"] == "5\u202f507"
    assert metrics_42["Cảnh báo đúng (illicit)"] == "1 / 50"
    assert len(at.warning) == 0

    # Step 43 (>= drift_step 43): warning appears with caught / total illicit count.
    at.slider(key="time_step").set_value(43).run()
    assert not at.exception
    assert len(at.warning) == 1
    assert "1 / 15" in at.warning[0].value

    # /drift was fetched only once during the entire session.
    assert fake.drift_calls == 1


def test_app_preserves_time_step_across_page_switches() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = FakeFinGuardClient()
    at.run()
    assert not at.exception

    at.slider(key="time_step").set_value(42).run()
    assert not at.exception
    assert at.slider(key="time_step").value == 42

    at.sidebar.radio(key="page").set_value("Đánh giá").run()
    assert not at.exception

    at.sidebar.radio(key="page").set_value("Drift").run()
    assert not at.exception

    at.sidebar.radio(key="page").set_value("Phát lại").run()
    assert not at.exception
    assert at.slider(key="time_step").value == 42


def test_app_drift_psi_conclusion_only_when_condition_holds() -> None:
    # Condition holds: AP drops > 50% (0.88 -> 0.25) while local PSI changes < 10%
    # (0.18 -> 0.17), even if aggregated PSI jumps sharply (0.50 -> 0.80).
    at_yes = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at_yes.session_state["api_client"] = FakeFinGuardClient(
        drift_payload=_make_drift_payload(
            ap_before=0.88,
            ap_from=0.25,
            psi_local_before=0.18,
            psi_local_from=0.17,
            psi_agg_before=0.50,
            psi_agg_from=0.80,
        )
    )
    at_yes.run()
    at_yes.sidebar.radio(key="page").set_value("Drift").run()
    assert not at_yes.exception

    drift_metrics = {m.label: m.value for m in at_yes.metric}
    local_psi_metrics = [
        (label, value)
        for label, value in drift_metrics.items()
        if "psi" in label.lower() and "cục bộ" in label.lower()
    ]
    assert len(local_psi_metrics) == 2
    assert {value for _, value in local_psi_metrics} == {"0.180", "0.170"}

    warnings_text = "\n".join(w.value for w in at_yes.warning)
    assert "theo dõi phân phối đầu vào là chưa đủ" in warnings_text.lower()
    assert "cục bộ" in warnings_text.lower()
    assert "đánh giá lại mô hình" in warnings_text.lower()
    assert "train lại" not in warnings_text.lower()

    # Condition does not hold: aggregated PSI is unchanged (0.50 -> 0.50) while local PSI
    # jumps sharply (0.18 -> 0.35). Must fail if implementation uses psi_aggregated.
    at_no = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at_no.session_state["api_client"] = FakeFinGuardClient(
        drift_payload=_make_drift_payload(
            ap_before=0.88,
            ap_from=0.25,
            psi_local_before=0.18,
            psi_local_from=0.35,
            psi_agg_before=0.50,
            psi_agg_from=0.50,
        )
    )
    at_no.run()
    at_no.sidebar.radio(key="page").set_value("Drift").run()
    assert not at_no.exception
    assert not any(
        "theo dõi phân phối đầu vào là chưa đủ" in w.value.lower()
        for w in at_no.warning
    )


def test_app_handles_non_json_html_response_at_health_and_inner_page() -> None:
    def html_on_health(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text="<html><body>Another service on port 8000</body></html>",
            headers={"content-type": "text/html"},
        )

    with client.FinGuardClient(
        base_url="http://wrong-service:8000",
        transport=httpx.MockTransport(html_on_health),
    ) as bad_health_api:
        at_health = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at_health.session_state["api_client"] = bad_health_api
        at_health.run()

    assert not at_health.exception
    assert len(at_health.error) == 1
    assert "http://wrong-service:8000" in at_health.error[0].value
    assert "FINGUARD_API_URL" in at_health.error[0].value

    def html_on_inner_page(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "E05"})
        return httpx.Response(
            200,
            text="<html><body>Unexpected HTML page</body></html>",
            headers={"content-type": "text/html"},
        )

    with client.FinGuardClient(
        base_url="http://wrong-service:8000",
        transport=httpx.MockTransport(html_on_inner_page),
    ) as bad_inner_api:
        at_inner = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at_inner.session_state["api_client"] = bad_inner_api
        at_inner.run()

    assert not at_inner.exception
    assert len(at_inner.error) == 1
    assert "http://wrong-service:8000" in at_inner.error[0].value
    assert "FINGUARD_API_URL" in at_inner.error[0].value


# --- Queue page & summarize_queue tests ---


class QueueFakeClient(FakeFinGuardClient):
    """Fake client with rich alert lists across all 15 steps and call counters."""

    def __init__(self) -> None:
        super().__init__()
        self.alerts_calls: dict[int, int] = {}
        self.snapshot_calls: dict[int, int] = {}

        # Step 35: 120 alerts so K=20, K=100, and K=200 produce distinct counts.
        # Top 20: 15 illicit, 1 licit, 4 unknown
        # Rank 21..100 (80 items): 25 illicit, 4 licit, 51 unknown -> top 100 = 40 / 5 / 55
        # Rank 101..120 (20 items): 2 illicit, 3 licit, 15 unknown -> top 200 = 42 / 8 / 70 (120 opened)
        step35_labels = (
            ["illicit"] * 15
            + ["licit"] * 1
            + ["unknown"] * 4
            + ["illicit"] * 25
            + ["licit"] * 4
            + ["unknown"] * 51
            + ["illicit"] * 2
            + ["licit"] * 3
            + ["unknown"] * 15
        )
        self._alerts[35] = [
            {
                "tx_id": 35000 + idx,
                "score": round(0.99 - idx * 0.002, 4),
                "label": lbl,
            }
            for idx, lbl in enumerate(step35_labels)
        ]
        self._snapshots[35] = {
            "time_step": 35,
            "transactions": 1200,
            "edges": 1450,
            "alerts": len(step35_labels),
            "labels": {"illicit": 60, "licit": 900, "unknown": 240},
        }

        # Step 43: 100 alerts, mostly unknown (0 illicit, 2 licit, 98 unknown).
        step43_labels = ["licit"] * 2 + ["unknown"] * 98
        self._alerts[43] = [
            {
                "tx_id": 43000 + idx,
                "score": round(0.90 - idx * 0.002, 4),
                "label": lbl,
            }
            for idx, lbl in enumerate(step43_labels)
        ]
        self._snapshots[43] = {
            "time_step": 43,
            "transactions": 900,
            "edges": 1000,
            "alerts": len(step43_labels),
            "labels": {"illicit": 15, "licit": 700, "unknown": 185},
        }

    def snapshot(self, step: int) -> dict[str, Any]:
        self.snapshot_calls[step] = self.snapshot_calls.get(step, 0) + 1
        return super().snapshot(step)

    def snapshot_alerts(
        self, step: int, limit: int = 50, offset: int = 0
    ) -> dict[str, Any]:
        self.alerts_calls[step] = self.alerts_calls.get(step, 0) + 1
        return super().snapshot_alerts(step, limit=limit, offset=offset)


def test_summarize_queue_manual_example_with_tie_break() -> None:
    alerts = [
        {"tx_id": 50, "score": 0.70, "label": "unknown"},
        {"tx_id": 30, "score": 0.85, "label": "licit"},
        {"tx_id": 10, "score": 0.85, "label": "illicit"},
        {"tx_id": 20, "score": 0.95, "label": "illicit"},
        {"tx_id": 40, "score": 0.60, "label": "illicit"},
        {"tx_id": 60, "score": 0.70, "label": "unknown"},
    ]
    original_order = [row["tx_id"] for row in alerts]

    summary = charts.summarize_queue(alerts, k=4, illicit_total=10)

    # Pure function: does not mutate input list.
    assert [row["tx_id"] for row in alerts] == original_order

    assert summary["k"] == 4
    assert summary["total_alerts"] == 6
    assert summary["reviewed"] == 4
    assert summary["illicit"] == 2
    assert summary["licit"] == 1
    assert summary["unknown"] == 1
    assert summary["illicit_total"] == 10
    assert summary["missed_illicit"] == 8
    assert summary["below_budget"] is False
    # Tied score 0.85 puts tx_id=10 before tx_id=30; tied score 0.70 puts tx_id=50 before tx_id=60.
    assert [item["tx_id"] for item in summary["items"]] == [20, 10, 30, 50]
    assert [item["rank"] for item in summary["items"]] == [1, 2, 3, 4]


def test_summarize_queue_k_larger_than_alerts_and_empty() -> None:
    few_alerts = [
        {"tx_id": 1, "score": 0.9, "label": "illicit"},
        {"tx_id": 2, "score": 0.8, "label": "licit"},
        {"tx_id": 3, "score": 0.7, "label": "unknown"},
    ]
    over_budget = charts.summarize_queue(few_alerts, k=100, illicit_total=5)
    assert over_budget["reviewed"] == 3
    assert over_budget["total_alerts"] == 3
    assert over_budget["illicit"] == 1
    assert over_budget["licit"] == 1
    assert over_budget["unknown"] == 1
    assert over_budget["missed_illicit"] == 4
    assert over_budget["below_budget"] is True
    assert len(over_budget["items"]) == 3

    empty = charts.summarize_queue([], k=20, illicit_total=7)
    assert empty["reviewed"] == 0
    assert empty["total_alerts"] == 0
    assert empty["illicit"] == 0
    assert empty["licit"] == 0
    assert empty["unknown"] == 0
    assert empty["illicit_total"] == 7
    assert empty["missed_illicit"] == 7
    assert empty["below_budget"] is True
    assert empty["items"] == []

    with pytest.raises(ValueError):
        charts.summarize_queue(few_alerts, k=0, illicit_total=5)


def test_build_queue_stacked_figure_structure_and_accessibility() -> None:
    summaries = []
    for step in range(35, 50):
        if step < 43:
            summaries.append(
                {
                    "time_step": step,
                    "reviewed": 100,
                    "illicit": 45,
                    "licit": 5,
                    "unknown": 50,
                    "missed_illicit": 10,
                }
            )
        else:
            summaries.append(
                {
                    "time_step": step,
                    "reviewed": 100,
                    "illicit": 0,
                    "licit": 2,
                    "unknown": 98,
                    "missed_illicit": 15,
                }
            )

    fig = charts.build_queue_stacked_figure(summaries, k=100, drift_step=43)
    assert isinstance(fig, go.Figure)
    assert fig.layout.barmode == "stack"
    assert [t.name for t in fig.data] == ["Bất hợp pháp", "Hợp pháp", "Chưa rõ"]
    assert all(len(t.x) == 15 for t in fig.data)

    # Distinct colors from palette AND distinct pattern shapes for color-vision accessibility.
    colors = [t.marker.color for t in fig.data]
    patterns = [t.marker.pattern.shape for t in fig.data]
    assert colors == [charts.COLOR_RED, charts.COLOR_BLUE, charts.COLOR_NEUTRAL]
    assert len(set(patterns)) == 3

    # Hover tooltips contain step and counts; drift vline sits at step 43.
    assert "Bước 43" in fig.data[2].hovertext[8]
    assert "Chưa rõ: 98" in fig.data[2].hovertext[8]
    assert any(s.x0 == 43 for s in fig.layout.shapes)

    empty_fig = charts.build_queue_stacked_figure([], k=100, drift_step=43)
    assert isinstance(empty_fig, go.Figure)


def test_app_queue_page_changes_with_k_caches_alerts_and_checks_copy() -> None:
    fake = QueueFakeClient()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = fake
    at.run()
    assert not at.exception

    # Sidebar places "Hàng đợi điều tra" immediately after "Phát lại".
    page_radio = at.sidebar.radio(key="page")
    assert list(page_radio.options) == [
        "Phát lại",
        "Hàng đợi điều tra",
        "Điều tra giao dịch mới",
        "Đánh giá",
        "Drift",
    ]

    page_radio.set_value("Hàng đợi điều tra").run()
    assert not at.exception

    # Default K is 100.
    assert at.radio(key="queue_k").value == 100
    metrics_100 = {m.label: m.value for m in at.metric}
    assert metrics_100 == {
        "Đã mở": "100",
        "Xác nhận bất hợp pháp": "40",
        "Xác nhận hợp pháp": "5",
        "Chưa rõ": "55",
    }
    assert len(at.info) == 0

    markdown_text = "\n".join(m.value for m in at.markdown)
    caption_text = "\n".join(c.value for c in at.caption)
    assert "20" in markdown_text and "60" in markdown_text
    assert "chưa rõ" in caption_text.lower()
    assert "không có nghĩa là cảnh báo sai" in caption_text.lower()

    # Forbidden terms ("recall", "precision") must not appear on the queue page.
    all_text = "\n".join(
        [h.value for h in at.header]
        + [s.value for s in at.subheader]
        + [m.label + " " + m.value for m in at.metric]
        + [m.value for m in at.markdown]
        + [c.value for c in at.caption]
        + [i.value for i in at.info]
    ).lower()
    assert "recall" not in all_text
    assert "precision" not in all_text

    # Table displays opened items with rank, tx_id, score, result columns.
    assert len(at.dataframe) == 1
    df_100 = at.dataframe[0].value
    assert list(df_100.columns) == ["Thứ hạng", "Mã giao dịch", "Điểm rủi ro", "Kết quả"]
    assert len(df_100) == 100

    # Change K to 20 -> counts and table rows update.
    at.radio(key="queue_k").set_value(20).run()
    assert not at.exception
    metrics_20 = {m.label: m.value for m in at.metric}
    assert metrics_20 == {
        "Đã mở": "20",
        "Xác nhận bất hợp pháp": "15",
        "Xác nhận hợp pháp": "1",
        "Chưa rõ": "4",
    }
    assert "45" in "\n".join(m.value for m in at.markdown)
    assert len(at.dataframe[0].value) == 20
    assert len(at.info) == 0

    # Change K to 200 (> 120 alerts on step 35) -> opens 120 and explains below-budget behavior.
    at.radio(key="queue_k").set_value(200).run()
    assert not at.exception
    metrics_200 = {m.label: m.value for m in at.metric}
    assert metrics_200 == {
        "Đã mở": "120",
        "Xác nhận bất hợp pháp": "42",
        "Xác nhận hợp pháp": "8",
        "Chưa rõ": "70",
    }
    assert len(at.info) == 1
    assert "vượt ngưỡng" in at.info[0].value.lower()
    assert "120" in at.info[0].value

    # Alerts for each of the 15 steps were fetched only once in the entire session.
    assert set(fake.alerts_calls) == set(range(35, 50))
    assert all(count == 1 for count in fake.alerts_calls.values())


def test_app_queue_page_preserves_time_step_across_pages() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = QueueFakeClient()
    at.run()
    assert not at.exception

    at.slider(key="time_step").set_value(42).run()
    assert at.slider(key="time_step").value == 42

    at.sidebar.radio(key="page").set_value("Hàng đợi điều tra").run()
    assert not at.exception
    assert at.slider(key="time_step").value == 42

    at.slider(key="time_step").set_value(43).run()
    assert not at.exception
    assert at.slider(key="time_step").value == 43
    metrics_43 = {m.label: m.value for m in at.metric}
    assert metrics_43["Xác nhận bất hợp pháp"] == "0"
    assert metrics_43["Chưa rõ"] == "98"

    at.sidebar.radio(key="page").set_value("Đánh giá").run()
    assert not at.exception
    at.sidebar.radio(key="page").set_value("Phát lại").run()
    assert not at.exception
    assert at.slider(key="time_step").value == 43


def test_app_queue_page_handles_api_errors_gracefully() -> None:
    class FailingHttpQueueClient(FakeFinGuardClient):
        def snapshot_alerts(
            self, step: int, limit: int = 50, offset: int = 0
        ) -> dict[str, Any]:
            if step == 36:
                raise client.ApiHttpError(500, "Internal Server Error")
            return super().snapshot_alerts(step, limit=limit, offset=offset)

    at_http = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at_http.session_state["api_client"] = FailingHttpQueueClient()
    at_http.run()
    at_http.sidebar.radio(key="page").set_value("Hàng đợi điều tra").run()
    assert not at_http.exception
    assert len(at_http.warning) == 1
    assert "500" in at_http.warning[0].value

    class FailingConnQueueClient(FakeFinGuardClient):
        def snapshot_alerts(
            self, step: int, limit: int = 50, offset: int = 0
        ) -> dict[str, Any]:
            if step == 36:
                raise client.ApiUnavailableError("Connection reset")
            return super().snapshot_alerts(step, limit=limit, offset=offset)

    at_conn = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at_conn.session_state["api_client"] = FailingConnQueueClient()
    at_conn.run()
    at_conn.sidebar.radio(key="page").set_value("Hàng đợi điều tra").run()
    assert not at_conn.exception
    assert len(at_conn.error) == 1
    assert "Không thể kết nối" in at_conn.error[0].value


# --- Casework page (/v2), reason translation, and related flow graph tests ---


class CaseworkFakeClient(FakeFinGuardClient):
    """In-memory fake API client supporting /v2 casework endpoints."""

    def __init__(
        self,
        *,
        v2_enabled: bool = True,
        fail_decision_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.v2_enabled = v2_enabled
        self.fail_decision_error = fail_decision_error
        self.queue_calls: list[tuple[int, int, int | None]] = []
        self._next_decision_id = 1
        self._decisions: dict[int, list[dict[str, Any]]] = {2001: [], 2002: [], 2003: []}
        self._txs: dict[int, dict[str, Any]] = {
            2001: {
                "tx_id": 2001,
                "timestamp": "2022-09-10T09:15:00",
                "from_bank": 10,
                "from_account": "ACC1",
                "to_bank": 20,
                "to_account": "ACC2",
                "amount_paid": 12500.5,
                "payment_currency": "US Dollar",
                "receiving_currency": "US Dollar",
                "payment_format": "Wire",
                "day": 10,
                "score": 0.9412,
                "rank": 1,
                "received_at": "2026-12-31T08:00:00Z",
                "model": "minute seed 42",
                "reasons": [
                    {"feature": "src_out_tx_24h", "value": 41.0, "contribution": 0.82},
                    {"feature": "format_6", "value": 1.0, "contribution": 0.35},
                ],
                "related": [
                    {
                        "tx_id": 1990,
                        "timestamp": "2022-09-10T08:00:00",
                        "src": "10:ACC1",
                        "dst": "30:ACC3",
                        "score": 0.44,
                        "seen_by_model": True,
                    },
                    {
                        "tx_id": 1980,
                        "timestamp": "2022-09-09T14:20:00",
                        "src": "40:ACC4",
                        "dst": "20:ACC2",
                        "score": None,
                        "seen_by_model": True,
                    },
                ],
            },
            2002: {
                "tx_id": 2002,
                "timestamp": "2022-09-10T11:40:00",
                "from_bank": 15,
                "from_account": "ACC9",
                "to_bank": 15,
                "to_account": "ACC8",
                "amount_paid": 3200.0,
                "payment_currency": "Euro",
                "receiving_currency": "US Dollar",
                "payment_format": "ACH",
                "day": 10,
                "score": 0.8735,
                "rank": 2,
                "received_at": "2026-12-31T08:05:00Z",
                "model": "minute seed 42",
                "reasons": [
                    {"feature": "same_bank", "value": 1.0, "contribution": 0.51},
                    {"feature": "pair_back_tx_72h", "value": 3.0, "contribution": 0.29},
                ],
                "related": [],
            },
            2003: {
                "tx_id": 2003,
                "timestamp": "2022-09-10T13:10:00",
                "from_bank": 30,
                "from_account": "ACC7",
                "to_bank": 40,
                "to_account": "ACC6",
                "amount_paid": 8100.0,
                "payment_currency": "US Dollar",
                "receiving_currency": "US Dollar",
                "payment_format": "Wire",
                "day": 10,
                "score": 0.8100,
                "rank": 3,
                "received_at": "2026-12-31T08:10:00Z",
                "model": "minute seed 42",
                "reasons": [],
                "related": [
                    {
                        "tx_id": 1995,
                        "timestamp": "2022-09-10T12:00:00",
                        "src": "30:ACC7",
                        "dst": "50:ACC5",
                        "score": 0.55,
                        "seen_by_model": False,
                    },
                ],
            },
        }

    def live_queue(
        self, day: int, k: int = 100, per_account: int | None = None
    ) -> dict[str, Any]:
        if not self.v2_enabled:
            raise client.ApiHttpError(404, "Not Found")
        self.queue_calls.append((day, k, per_account))
        if day != 10:
            return {"day": day, "k": k, "received": 0, "items": []}
        tx_order = (2001, 2003) if per_account == 1 else (2001, 2002)
        items = []
        for tx_id in tx_order[:k]:
            tx = self._txs[tx_id]
            tx_decisions = self._decisions[tx_id]
            latest = tx_decisions[0]["decision"] if tx_decisions else None
            items.append({
                "tx_id": tx["tx_id"],
                "timestamp": tx["timestamp"],
                "from_bank": tx["from_bank"],
                "from_account": tx["from_account"],
                "to_bank": tx["to_bank"],
                "to_account": tx["to_account"],
                "amount_paid": tx["amount_paid"],
                "payment_currency": tx["payment_currency"],
                "receiving_currency": tx["receiving_currency"],
                "payment_format": tx["payment_format"],
                "rank": tx["rank"],
                "score": tx["score"],
                "decision": latest,
            })
        return {"day": day, "k": k, "received": len(items), "items": items}

    def live_transaction(self, tx_id: int) -> dict[str, Any]:
        if not self.v2_enabled:
            raise client.ApiHttpError(404, "Not Found")
        if tx_id not in self._txs:
            raise client.ApiHttpError(404, f"Unknown scored tx_id: {tx_id}")
        return {**self._txs[tx_id], "decisions": list(self._decisions[tx_id])}

    def record_decision(
        self, tx_id: int, decision: str, note: str = ""
    ) -> dict[str, Any]:
        if not self.v2_enabled:
            raise client.ApiHttpError(404, "Not Found")
        if self.fail_decision_error is not None:
            raise self.fail_decision_error
        record = {
            "id": self._next_decision_id,
            "tx_id": tx_id,
            "decision": decision,
            "note": note,
            "created_at": f"2026-12-31T08:00:{self._next_decision_id:02d}Z",
        }
        self._next_decision_id += 1
        self._decisions[tx_id].insert(0, record)
        return record


def test_client_calls_v2_casework_endpoints() -> None:
    seen: list[tuple[str, str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.content))
        if request.url.path == "/v2/queue":
            return httpx.Response(200, json={"day": 6, "k": 50, "received": 0, "items": []})
        if request.url.path == "/v2/transactions/2001":
            return httpx.Response(200, json={"tx_id": 2001, "decisions": []})
        if request.url.path == "/v2/transactions/2001/decisions":
            return httpx.Response(
                201,
                json={
                    "id": 1,
                    "tx_id": 2001,
                    "decision": "suspicious",
                    "note": "Check wire",
                    "created_at": "2026-12-31T08:00:00Z",
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    with client.FinGuardClient(
        base_url="http://fake-api:8000", transport=httpx.MockTransport(handler)
    ) as api:
        assert api.live_queue(6, k=50)["day"] == 6
        assert api.live_queue(6, k=50, per_account=1)["day"] == 6
        assert api.live_transaction(2001)["tx_id"] == 2001
        created = api.record_decision(2001, "suspicious", note="Check wire")
        assert created["decision"] == "suspicious"

    assert any(m == "GET" and u.endswith("/v2/queue?day=6&k=50") for m, u, _ in seen)
    assert any(m == "GET" and u.endswith("/v2/queue?day=6&k=50&per_account=1") for m, u, _ in seen)
    assert any(m == "GET" and u.endswith("/v2/transactions/2001") for m, u, _ in seen)
    assert any(
        m == "POST" and u.endswith("/v2/transactions/2001/decisions") and b"Check wire" in body
        for m, u, body in seen
    )


def test_explain_reason_covers_every_tx_and_history_feature_column() -> None:
    from finguard.ibm.columns import CURRENCIES, PAYMENT_FORMATS, TX_FEATURES
    from finguard.replay.history import HISTORY_FEATURES

    # Dashboard lookup lists stay in sync with finguard.ibm.columns without importing it.
    assert list(casework.CURRENCIES) == CURRENCIES
    assert list(casework.PAYMENT_FORMATS) == PAYMENT_FORMATS
    import ast
    for fname in ("app.py", "casework.py", "charts.py", "client.py"):
        tree = ast.parse((DASHBOARD_DIR / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not a.name.startswith("finguard") for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("finguard")

    # Exact example from the specification.
    assert (
        casework.explain_reason("src_out_tx_24h", 41)
        == "Bên gửi đã chuyển 41 giao dịch trong 24 giờ trước đó"
    )
    assert casework.explain_reason("hour", 0.375) == "Thời điểm giao dịch trong ngày lúc 09:00"
    assert "72 giờ trước đó" in casework.explain_reason("minutes_since_pair", 4320)
    assert "15 phút" in casework.explain_reason("minutes_since_src_out", 15)
    assert "2 giờ 30 phút" in casework.explain_reason("minutes_since_dst_in", 150)

    all_columns = TX_FEATURES + HISTORY_FEATURES
    assert len(all_columns) == 87
    for col in all_columns:
        sentence = casework.explain_reason(col, 1.0)
        assert isinstance(sentence, str) and len(sentence) > 10
        # Must not hit the raw-name fallback for any known feature.
        assert col not in sentence, f"Feature {col} fell back to generic text: {sentence}"


def test_build_related_flow_figure_distinguishes_current_and_draws_arrows() -> None:
    detail = {
        "tx_id": 2001,
        "timestamp": "2022-09-06T09:15:00",
        "from_bank": 10,
        "from_account": "ACC1",
        "to_bank": 20,
        "to_account": "ACC2",
        "amount_paid": 12500.5,
        "payment_currency": "US Dollar",
        "score": 0.9412,
        "related": [
            {
                "tx_id": 1990,
                "timestamp": "2022-09-06T08:00:00",
                "src": "10:ACC1",
                "dst": "20:ACC2",
                "score": 0.55,
            },
            {
                "tx_id": 1989,
                "timestamp": "2022-09-06T07:30:00",
                "src": "30:ACC3",
                "dst": "10:ACC1",
                "score": None,
            },
        ],
    }
    fig = charts.build_related_flow_figure(detail)
    assert isinstance(fig, go.Figure)
    current_trace = next(t for t in fig.data if t.name == "Giao dịch đang xem")
    assert current_trace.line.color == charts.COLOR_ORANGE
    # One orange arrow for inspected tx + two arrows for the two related edges.
    assert len(fig.layout.annotations) == 3
    assert any(ann.arrowcolor == charts.COLOR_ORANGE for ann in fig.layout.annotations)

    # Empty related and self-transfer both render cleanly without errors.
    empty_rel_fig = charts.build_related_flow_figure({**detail, "related": []})
    assert isinstance(empty_rel_fig, go.Figure)
    assert len(empty_rel_fig.layout.annotations) == 1

    self_tx_fig = charts.build_related_flow_figure(
        {**detail, "to_bank": 10, "to_account": "ACC1", "related": []}
    )
    assert isinstance(self_tx_fig, go.Figure)


def test_app_casework_select_row_record_decision_and_update_progress() -> None:
    fake = CaseworkFakeClient()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = fake
    at.run()
    assert not at.exception

    at.sidebar.radio(key="page").set_value("Điều tra giao dịch mới").run()
    assert not at.exception

    # Initial progress and queue table structure.
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "Đã xử lý 0 trong 2" in markdown_text
    queue_df = at.dataframe[0].value
    assert list(queue_df.columns) == [
        "Thứ hạng",
        "Mã",
        "Điểm",
        "Giờ",
        "Tài khoản gửi",
        "Tài khoản nhận",
        "Số tiền",
        "Quyết định",
    ]
    assert list(queue_df["Quyết định"]) == ["Chưa xử lý", "Chưa xử lý"]

    # Fixed footer disclaimer is present.
    captions = "\n".join(c.value for c in at.caption).lower()
    assert "gợi ý thứ tự mở" in captions and "không phải kết luận" in captions

    # Select row 2 (tx_id=2002) and verify its reasons in Vietnamese.
    at.selectbox(key="casework_selected_tx_id").set_value(2002).run()
    assert not at.exception
    md_2002 = "\n".join(m.value for m in at.markdown)
    assert "Tài khoản gửi và nhận thuộc cùng một ngân hàng" in md_2002
    assert "Bên nhận đã chuyển ngược lại cho bên gửi 3 giao dịch trong 72 giờ trước đó" in md_2002

    # Enter note and click "Đáng ngờ" -> progress, table, and decision history update immediately.
    at.text_area(key="casework_note_2002").set_value("Chuyển ngược nhiều lần").run()
    at.button(key="casework_btn_suspicious").click().run()
    assert not at.exception

    md_after = "\n".join(m.value for m in at.markdown)
    assert "Đã xử lý 1 trong 2" in md_after
    updated_queue = at.dataframe[0].value
    row_2002 = updated_queue.loc[updated_queue["Mã"] == 2002].iloc[0]
    assert row_2002["Quyết định"] == "Đáng ngờ"
    # Second dataframe on the page is the decision history table.
    history_df = at.dataframe[1].value
    assert len(history_df) == 1
    assert history_df.iloc[0]["Quyết định"] == "Đáng ngờ"
    assert history_df.iloc[0]["Ghi chú"] == "Chuyển ngược nhiều lần"
    assert at.text_area(key="casework_note_2002").value == ""


def test_app_casework_shows_guidance_when_v2_not_enabled() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = CaseworkFakeClient(v2_enabled=False)
    at.run()
    at.sidebar.radio(key="page").set_value("Điều tra giao dịch mới").run()

    assert not at.exception
    # Must NOT show red error box when /v2 returns 404.
    assert len(at.error) == 0
    guidance = "\n".join(
        [i.value for i in at.info]
        + [m.value for m in at.markdown]
        + [c.value for c in at.code]
    )
    assert "FINGUARD_LIVE_DIR" in guidance


def test_app_casework_keeps_note_when_decision_post_fails() -> None:
    fake = CaseworkFakeClient(
        fail_decision_error=client.ApiHttpError(500, "SQLite busy")
    )
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = fake
    at.run()
    at.sidebar.radio(key="page").set_value("Điều tra giao dịch mới").run()
    assert not at.exception

    draft_note = "Cần kiểm tra thêm nguồn tiền từ ngân hàng 10"
    at.text_area(key="casework_note_2001").set_value(draft_note).run()
    at.button(key="casework_btn_needs_more").click().run()

    assert not at.exception
    assert len(at.warning) >= 1
    assert "SQLite busy" in at.warning[0].value
    assert at.text_area(key="casework_note_2001").value == draft_note
    assert "Đã xử lý 0 trong 2" in "\n".join(m.value for m in at.markdown)


def test_build_related_flow_figure_marks_late_arrivals_with_text_and_style() -> None:
    detail = {
        "tx_id": 2003,
        "timestamp": "2022-09-10T13:10:00",
        "from_bank": 30,
        "from_account": "ACC7",
        "to_bank": 40,
        "to_account": "ACC6",
        "amount_paid": 8100.0,
        "payment_currency": "US Dollar",
        "score": 0.81,
        "related": [
            {
                "tx_id": 1990,
                "timestamp": "2022-09-10T11:00:00",
                "src": "30:ACC7",
                "dst": "50:ACC5",
                "score": 0.40,
                "seen_by_model": True,
            },
            {
                "tx_id": 1995,
                "timestamp": "2022-09-10T12:00:00",
                "src": "30:ACC7",
                "dst": "50:ACC5",
                "score": 0.55,
                "seen_by_model": False,
            },
        ],
    }
    fig = charts.build_related_flow_figure(detail)
    assert "tới trễ" in fig.layout.title.text.lower()
    late_line = next(t for t in fig.data if "Tới trễ" in (t.name or ""))
    assert late_line.line.dash == "dash"
    late_label = next(t for t in fig.data if t.name == "Nhãn giao dịch tới trễ")
    assert late_label.marker.symbol == "x"
    assert "Tới trễ" in list(late_label.text)
    assert "mô hình chưa thấy lúc chấm" in late_label.hovertext[0].lower()


def test_app_casework_per_account_toggle_and_late_arrival_text() -> None:
    fake = CaseworkFakeClient()
    at = AppTest.from_file(str(APP_PATH), default_timeout=15)
    at.session_state["api_client"] = fake
    at.run()
    at.sidebar.radio(key="page").set_value("Điều tra giao dịch mới").run()
    assert not at.exception

    # Toggle defaults to OFF and shows the HI-Small 7% / 13% note next to it.
    toggle = at.toggle(key="casework_per_account")
    assert toggle.value is False
    assert fake.queue_calls[-1] == (10, 100, None)
    captions = "\n".join(c.value for c in at.caption)
    assert "200" in captions and "500" in captions
    assert "7%" in captions and "13%" in captions and "HI-Small" in captions

    # Detail shows received_at and model.
    md_initial = "\n".join(m.value for m in at.markdown)
    assert "2026-12-31T08:00:00Z" in md_initial
    assert "minute seed 42" in md_initial
    assert len(at.warning) == 0

    # Turn toggle ON -> requests per_account=1 and shows day ranks (1 and 3).
    toggle.set_value(True).run()
    assert not at.exception
    assert fake.queue_calls[-1] == (10, 100, 1)
    queue_df = at.dataframe[0].value
    assert list(queue_df["Mã"]) == [2001, 2003]
    assert list(queue_df["Thứ hạng"]) == [1, 3]

    # Select tx 2003 (which has a late related tx 1995) -> explicit Vietnamese text marks it.
    at.selectbox(key="casework_selected_tx_id").set_value(2003).run()
    assert not at.exception
    warnings = "\n".join(w.value for w in at.warning).lower()
    assert "tới trễ" in warnings and "mô hình chưa thấy" in warnings
    md_2003 = "\n".join(m.value for m in at.markdown)
    assert "Tới trễ" in md_2003 and "1995" in md_2003

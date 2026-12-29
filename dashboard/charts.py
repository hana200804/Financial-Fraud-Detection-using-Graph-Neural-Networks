from __future__ import annotations

import math
from typing import Any

import networkx as nx
import plotly.graph_objects as go

# Consistent entity color palette across all pages.
# Red is strictly reserved for illicit transactions and alerts.
COLOR_BLUE = "#2a78d6"
COLOR_ORANGE = "#eb6834"
COLOR_GREEN = "#1baf7a"
COLOR_RED = "#d62728"
COLOR_NEUTRAL = "#64748b"
COLOR_EDGE = "#94a3b8"

LABEL_VI = {
    "illicit": "Bất hợp pháp (illicit)",
    "licit": "Hợp pháp (licit)",
    "unknown": "Chưa có nhãn (unknown)",
}

PERIOD_STYLES = {
    "all": ("Toàn bộ (35–49)", COLOR_BLUE),
    "before_43": ("Trước bước 43", COLOR_GREEN),
    "from_43": ("Từ bước 43", COLOR_ORANGE),
}

METRIC_LABELS = {
    "average_precision": "Average Precision (AP)",
    "f1": "F1",
}


def _clean_number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(num) or math.isinf(num)) else num


def _fmt_number(value: float | None, digits: int = 4, signed: bool = False) -> str:
    if value is None:
        return "Không xác định"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color=COLOR_NEUTRAL),
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=320,
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def _drift_x_range(steps: list[dict[str, Any]]) -> list[float] | None:
    if not steps:
        return None
    xs = [int(item["time_step"]) for item in steps]
    return [min(xs) - 0.5, max(xs) + 0.5]


def _add_drift_vline(fig: go.Figure, drift_step: int) -> None:
    fig.add_vline(
        x=drift_step,
        line_dash="dash",
        line_color=COLOR_ORANGE,
        line_width=1.5,
        annotation_text=f"Bước {drift_step} (mốc drift)",
        annotation_position="top right",
    )


def build_transaction_graph_figure(
    graph_data: dict[str, Any], seed: int = 42
) -> go.Figure:
    """Build a directed transaction neighborhood graph using a deterministic NetworkX layout."""
    center = graph_data.get("center")
    nodes = list(graph_data.get("nodes") or [])
    edges = list(graph_data.get("edges") or [])
    truncated = bool(graph_data.get("truncated", False))

    if not nodes:
        return _empty_figure(
            "Mạng lưới giao dịch",
            "Không có dữ liệu mạng lưới để hiển thị.",
        )

    graph = nx.DiGraph()
    for node in nodes:
        graph.add_node(node["tx_id"])

    valid_edges: list[tuple[Any, Any]] = []
    for edge in edges:
        src = edge.get("src")
        dst = edge.get("dst")
        if src in graph and dst in graph:
            graph.add_edge(src, dst)
            valid_edges.append((src, dst))

    if len(graph) == 1:
        only_node = next(iter(graph.nodes))
        pos = {only_node: (0.0, 0.0)}
    else:
        pos = nx.spring_layout(graph, seed=seed)

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    annotations: list[dict[str, Any]] = []
    for src, dst in valid_edges:
        x0, y0 = float(pos[src][0]), float(pos[src][1])
        x1, y1 = float(pos[dst][0]), float(pos[dst][1])
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        if src != dst:
            x_tip = x0 + 0.85 * (x1 - x0)
            y_tip = y0 + 0.85 * (y1 - y0)
            annotations.append(
                dict(
                    x=x_tip,
                    y=y_tip,
                    ax=x0,
                    ay=y0,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=3,
                    arrowsize=1.1,
                    arrowwidth=1.2,
                    arrowcolor=COLOR_NEUTRAL,
                    opacity=0.75,
                )
            )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            name="Dòng tiền",
            line=dict(color=COLOR_EDGE, width=1.4),
            hoverinfo="skip",
        )
    )

    # Separate nodes into three distinct visual categories by both shape and color.
    categories = [
        (
            "Giao dịch đang xem",
            "star",
            COLOR_ORANGE,
            20,
            "#111827",
            2.0,
            [n for n in nodes if n["tx_id"] == center],
        ),
        (
            "Cảnh báo",
            "diamond",
            COLOR_RED,
            14,
            "#7f1d1d",
            1.2,
            [n for n in nodes if n["tx_id"] != center and bool(n.get("alert"))],
        ),
        (
            "Giao dịch thường",
            "circle",
            COLOR_BLUE,
            11,
            "#1e3a8a",
            1.0,
            [n for n in nodes if n["tx_id"] != center and not bool(n.get("alert"))],
        ),
    ]

    for name, symbol, color, size, line_color, line_width, group in categories:
        if not group:
            continue
        xs = [float(pos[n["tx_id"]][0]) for n in group]
        ys = [float(pos[n["tx_id"]][1]) for n in group]
        tx_ids = [n["tx_id"] for n in group]
        hovers = []
        for n in group:
            score_txt = _fmt_number(_clean_number(n.get("score")))
            raw_label = str(n.get("label", "unknown"))
            label_txt = LABEL_VI.get(raw_label, raw_label)
            alert_txt = "Có" if n.get("alert") else "Không"
            dist_txt = n.get("distance", "?")
            hovers.append(
                f"tx_id: {n['tx_id']}<br>"
                f"Điểm rủi ro: {score_txt}<br>"
                f"Nhãn lịch sử: {label_txt}<br>"
                f"Cảnh báo: {alert_txt}<br>"
                f"Khoảng cách: {dist_txt} bước"
            )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers",
                name=name,
                customdata=tx_ids,
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    symbol=symbol,
                    color=color,
                    size=size,
                    line=dict(color=line_color, width=line_width),
                ),
            )
        )

    suffix = " (đã cắt gọn theo giới hạn nút)" if truncated else ""
    fig.update_layout(
        title=f"Mạng lưới dòng tiền quanh giao dịch {center}{suffix}",
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=460,
        margin=dict(l=20, r=20, t=70, b=20),
    )
    return fig


def build_evaluation_ap_figure(
    evaluation_data: dict[str, Any], selected_run: str | None = None
) -> go.Figure:
    """Compare validation and test Average Precision across all models, highlighting the selected one."""
    runs = list(evaluation_data.get("runs") or [])
    if not runs:
        return _empty_figure(
            "Average Precision trên validation và test",
            "Chưa có dữ liệu đánh giá mô hình.",
        )

    labels: list[str] = []
    val_means: list[float | None] = []
    val_stds: list[float | None] = []
    test_means: list[float | None] = []
    test_stds: list[float | None] = []
    is_selected_flags: list[bool] = []

    for item in runs:
        run_id = str(item["run"])
        is_sel = selected_run is not None and run_id == selected_run
        is_selected_flags.append(is_sel)
        labels.append(f"★ {run_id}" if is_sel else run_id)

        val_ap = (item.get("val") or {}).get("average_precision") or {}
        test_ap = (item.get("test") or {}).get("average_precision") or {}
        val_means.append(_clean_number(val_ap.get("mean")))
        val_stds.append(_clean_number(val_ap.get("std")))
        test_means.append(_clean_number(test_ap.get("mean")))
        test_stds.append(_clean_number(test_ap.get("std")))

    opacities = [1.0 if sel else 0.72 for sel in is_selected_flags]
    border_colors = [COLOR_ORANGE if sel else "rgba(0,0,0,0)" for sel in is_selected_flags]
    border_widths = [3 if sel else 0 for sel in is_selected_flags]

    val_err = (
        dict(type="data", array=val_stds, visible=True)
        if any(s is not None for s in val_stds)
        else None
    )
    test_err = (
        dict(type="data", array=test_stds, visible=True)
        if any(s is not None for s in test_stds)
        else None
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Validation (bước 30–34)",
            x=labels,
            y=val_means,
            error_y=val_err,
            marker=dict(
                color=COLOR_BLUE,
                opacity=opacities,
                line=dict(color=border_colors, width=border_widths),
            ),
            hovertemplate="Mô hình: %{x}<br>Validation AP: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Test (bước 35–49)",
            x=labels,
            y=test_means,
            error_y=test_err,
            marker=dict(
                color=COLOR_GREEN,
                opacity=opacities,
                line=dict(color=border_colors, width=border_widths),
            ),
            hovertemplate="Mô hình: %{x}<br>Test AP: %{y:.4f}<extra></extra>",
        )
    )

    for idx, is_sel in enumerate(is_selected_flags):
        if not is_sel:
            continue
        candidates = [v for v in (val_means[idx], test_means[idx]) if v is not None]
        y_pos = min(max(candidates) + 0.06, 1.04) if candidates else 0.95
        fig.add_annotation(
            x=labels[idx],
            y=y_pos,
            text="Mô hình được chọn",
            showarrow=False,
            font=dict(color=COLOR_ORANGE, size=12),
        )

    fig.update_layout(
        title="So sánh Average Precision (AP) trên tập validation và test",
        barmode="group",
        xaxis_title="Mô hình",
        yaxis_title="Average Precision (tỷ lệ 0–1)",
        yaxis=dict(range=[0, 1.08]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=430,
        margin=dict(l=60, r=20, t=75, b=60),
    )
    return fig


def build_comparisons_figure(
    comparisons: list[dict[str, Any]], metric: str = "average_precision"
) -> go.Figure:
    """Plot paired model differences with 95% confidence intervals and a zero reference line."""
    metric_label = METRIC_LABELS.get(metric, metric)
    filtered = [
        row for row in (comparisons or []) if row.get("metric", metric) == metric
    ]
    if not filtered:
        return _empty_figure(
            f"So sánh theo cặp — {metric_label}",
            "Không có dữ liệu cặp so sánh cho chỉ số này.",
        )

    periods_present = list(dict.fromkeys(str(row.get("period", "all")) for row in filtered))
    ordered_periods = [p for p in ("all", "before_43", "from_43") if p in periods_present]
    ordered_periods.extend(p for p in periods_present if p not in ordered_periods)
    multi_period = len(ordered_periods) > 1

    fig = go.Figure()
    for period in ordered_periods:
        period_label, color = PERIOD_STYLES.get(period, (period, COLOR_NEUTRAL))
        rows = [r for r in filtered if str(r.get("period", "all")) == period]
        ys: list[str] = []
        diffs: list[float | None] = []
        err_plus: list[float | None] = []
        err_minus: list[float | None] = []
        hovers: list[str] = []

        for row in rows:
            name = str(row.get("name", ""))
            run_a = str(row.get("a", ""))
            run_b = str(row.get("b", ""))
            base_label = f"{name} ({run_a} − {run_b})"
            ys.append(f"{base_label} [{period_label}]" if multi_period else base_label)

            diff = _clean_number(row.get("difference"))
            low = _clean_number(row.get("low"))
            high = _clean_number(row.get("high"))
            diffs.append(diff)
            err_plus.append((high - diff) if (diff is not None and high is not None) else None)
            err_minus.append((diff - low) if (diff is not None and low is not None) else None)
            hovers.append(
                f"{base_label}<br>"
                f"Giai đoạn: {period_label}<br>"
                f"Chênh lệch: {_fmt_number(diff, signed=True)}<br>"
                f"Khoảng tin cậy 95%: [{_fmt_number(low, signed=True)}, {_fmt_number(high, signed=True)}]"
            )

        fig.add_trace(
            go.Scatter(
                x=diffs,
                y=ys,
                mode="markers",
                name=period_label,
                marker=dict(color=color, size=10),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=err_plus,
                    arrayminus=err_minus,
                    visible=True,
                ),
                hovertext=hovers,
                hoverinfo="text",
            )
        )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLOR_NEUTRAL,
        line_width=1.5,
        annotation_text="Mốc 0 (không khác biệt)",
        annotation_position="top",
    )

    fig.update_layout(
        title=f"So sánh hiệu năng theo cặp — {metric_label} (khoảng tin cậy 95%)",
        xaxis_title=f"Chênh lệch {metric_label} (A − B, đơn vị chỉ số)",
        yaxis_title="Cặp mô hình so sánh",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=max(320, 70 * len(filtered) + 120),
        margin=dict(l=220, r=30, t=75, b=55),
    )
    return fig


def build_drift_metrics_figure(drift_data: dict[str, Any]) -> go.Figure:
    """Plot AP and F1 over time steps with the drift step marked; null values stay as gaps."""
    steps = sorted(drift_data.get("steps") or [], key=lambda s: int(s["time_step"]))
    if not steps:
        return _empty_figure(
            "Hiệu năng AP và F1 theo thời gian",
            "Chưa có dữ liệu drift theo time step.",
        )

    drift_step = int(drift_data.get("drift_step", 43))
    xs = [int(s["time_step"]) for s in steps]
    aps = [_clean_number(s.get("average_precision")) for s in steps]
    f1s = [_clean_number(s.get("f1")) for s in steps]
    x_range = _drift_x_range(steps)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=aps,
            mode="lines+markers",
            name="Average Precision (AP)",
            line=dict(color=COLOR_BLUE, width=2.2),
            marker=dict(size=7),
            connectgaps=False,
            hovertemplate="Bước %{x}<br>AP: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=f1s,
            mode="lines+markers",
            name="F1 (lớp bất hợp pháp)",
            line=dict(color=COLOR_GREEN, width=2.2),
            marker=dict(size=7),
            connectgaps=False,
            hovertemplate="Bước %{x}<br>F1: %{y:.4f}<extra></extra>",
        )
    )
    _add_drift_vline(fig, drift_step)

    fig.update_layout(
        title="Hiệu năng mô hình được chọn (AP và F1) theo time step",
        xaxis_title="Time step",
        yaxis_title="Giá trị chỉ số (tỷ lệ 0–1)",
        xaxis=dict(range=x_range, dtick=1),
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=360,
        margin=dict(l=65, r=25, t=70, b=45),
    )
    return fig


def build_drift_illicit_figure(drift_data: dict[str, Any]) -> go.Figure:
    """Plot illicit transaction count per time step on the same x-axis as drift metrics."""
    steps = sorted(drift_data.get("steps") or [], key=lambda s: int(s["time_step"]))
    if not steps:
        return _empty_figure(
            "Số giao dịch bất hợp pháp theo time step",
            "Chưa có dữ liệu số giao dịch bất hợp pháp.",
        )

    drift_step = int(drift_data.get("drift_step", 43))
    xs = [int(s["time_step"]) for s in steps]
    illicit_counts = [_clean_number(s.get("illicit")) for s in steps]
    x_range = _drift_x_range(steps)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=xs,
            y=illicit_counts,
            name="Giao dịch bất hợp pháp (illicit)",
            marker=dict(color=COLOR_RED),
            hovertemplate="Bước %{x}<br>Số giao dịch illicit: %{y}<extra></extra>",
        )
    )
    _add_drift_vline(fig, drift_step)

    fig.update_layout(
        title="Số lượng giao dịch bất hợp pháp (illicit) theo time step",
        xaxis_title="Time step",
        yaxis_title="Số giao dịch bất hợp pháp (giao dịch)",
        xaxis=dict(range=x_range, dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=300,
        margin=dict(l=65, r=25, t=65, b=45),
    )
    return fig


def build_drift_psi_figure(drift_data: dict[str, Any]) -> go.Figure:
    """Plot mean PSI for local and aggregated feature groups on the same x-axis."""
    steps = sorted(drift_data.get("steps") or [], key=lambda s: int(s["time_step"]))
    if not steps:
        return _empty_figure(
            "Dịch chuyển phân phối đặc trưng (PSI) theo time step",
            "Chưa có dữ liệu PSI theo time step.",
        )

    drift_step = int(drift_data.get("drift_step", 43))
    xs = [int(s["time_step"]) for s in steps]
    psi_local = [_clean_number(s.get("psi_local")) for s in steps]
    psi_agg = [_clean_number(s.get("psi_aggregated")) for s in steps]
    x_range = _drift_x_range(steps)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=psi_local,
            mode="lines+markers",
            name="PSI đặc trưng cục bộ (local)",
            line=dict(color=COLOR_BLUE, width=2.2),
            marker=dict(size=7),
            connectgaps=False,
            hovertemplate="Bước %{x}<br>PSI local: %{y:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=psi_agg,
            mode="lines+markers",
            name="PSI đặc trưng tổng hợp (aggregated)",
            line=dict(color=COLOR_ORANGE, width=2.2),
            marker=dict(size=7),
            connectgaps=False,
            hovertemplate="Bước %{x}<br>PSI aggregated: %{y:.4f}<extra></extra>",
        )
    )
    _add_drift_vline(fig, drift_step)

    fig.update_layout(
        title="Chỉ số dịch chuyển phân phối (PSI) theo time step",
        xaxis_title="Time step",
        yaxis_title="PSI trung bình (không đơn vị)",
        xaxis=dict(range=x_range, dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=320,
        margin=dict(l=65, r=25, t=65, b=45),
    )
    return fig

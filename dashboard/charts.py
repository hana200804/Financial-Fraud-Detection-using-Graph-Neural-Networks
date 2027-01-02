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
COLOR_ARROW = "#e2e8f0"

NARROW_SPACE = "\u202f"

LABEL_VI = {
    "illicit": "Bất hợp pháp (illicit)",
    "licit": "Hợp pháp (licit)",
    "unknown": "Chưa có nhãn (unknown)",
}

QUEUE_BUDGETS: tuple[int, ...] = (20, 50, 100, 200, 500)
DEFAULT_QUEUE_K = 100

QUEUE_LABEL_VI = {
    "illicit": "Bất hợp pháp",
    "licit": "Hợp pháp",
    "unknown": "Chưa rõ",
}

PERIOD_LABELS = {
    "all": "Toàn bộ",
    "before_43": "Trước bước 43",
    "from_43": "Từ bước 43",
}

PERIOD_STYLES = {
    "all": ("Toàn bộ", COLOR_BLUE),
    "before_43": ("Trước bước 43", COLOR_GREEN),
    "from_43": ("Từ bước 43", COLOR_ORANGE),
}

METRIC_LABELS = {
    "average_precision": "Average Precision (AP)",
    "f1": "F1",
}

RUN_BASE_NAMES: dict[str, str] = {
    "E01": "Logistic Regression · local",
    "E02": "Logistic Regression · all",
    "E03": "Random Forest · local",
    "E04": "Random Forest · all",
    "E05": "XGBoost · local",
    "E06": "XGBoost · all",
    "E07": "MLP · local",
    "E08": "MLP · all",
    "E09": "GCN · local",
    "E10": "GraphSAGE · local",
    "E11": "GAT · local",
    "E12": "GCN · all",
    "E13": "GraphSAGE · all",
    "E14": "GAT · all",
    "E15": "Random Forest + GCN · local",
    "E16": "Random Forest + GraphSAGE · local",
    "E17": "Random Forest + GCN · all",
    "E03H": "Random Forest (bước 21–29) · local",
    "E04H": "Random Forest (bước 21–29) · all",
}

MODE_SUFFIX_VI = {
    "in_sample": "học chung nhãn",
    "holdout": "tách time step",
}

CONTROL_BASE_RUNS = frozenset({"E03H", "E04H"})


def format_int(value: int | float) -> str:
    """Format integer counts with a narrow no-break space as thousands separator."""
    return f"{int(value):,}".replace(",", NARROW_SPACE)


def format_run_label(run_id: str) -> str:
    """Translate an experiment code such as E05 or E15/holdout into a readable Vietnamese label."""
    code, sep, mode = run_id.partition("/")
    if code in RUN_BASE_NAMES:
        name = RUN_BASE_NAMES[code]
    elif code.endswith("T") and code[:-1] in RUN_BASE_NAMES:
        name = f"{RUN_BASE_NAMES[code[:-1]]}, có time_step"
    else:
        return run_id

    if sep:
        mode_vi = MODE_SUFFIX_VI.get(mode)
        if mode_vi is None:
            return run_id
        name = f"{name}, {mode_vi}"

    return f"{name} ({run_id})"


def is_auxiliary_run(run_id: str) -> bool:
    """Return True for supplementary (trailing T) and control (E03H, E04H) experiments."""
    base = run_id.split("/", 1)[0]
    return base.endswith("T") or base in CONTROL_BASE_RUNS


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


def _mean_valid(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [_clean_number(row.get(key)) for row in rows]
    clean = [v for v in vals if v is not None]
    return (sum(clean) / len(clean)) if clean else None


def summarize_queue(
    alerts: list[dict[str, Any]],
    k: int,
    illicit_total: int,
) -> dict[str, Any]:
    """Summarize opening the top-k thresholded alerts for one time step.

    Alerts are ranked by descending score, breaking ties by ascending tx_id.
    Pure function without Streamlit dependencies so it can be unit-tested directly.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k phải là số nguyên dương.")

    illicit_total_int = int(illicit_total)
    if illicit_total_int < 0:
        raise ValueError("illicit_total không được âm.")

    ordered = sorted(
        alerts or [],
        key=lambda row: (-float(row["score"]), int(row["tx_id"])),
    )
    opened = ordered[:k]

    illicit = sum(1 for item in opened if item.get("label") == "illicit")
    licit = sum(1 for item in opened if item.get("label") == "licit")
    unknown = len(opened) - illicit - licit
    reviewed = len(opened)
    missed_illicit = max(0, illicit_total_int - illicit)

    items = [
        {
            "rank": rank,
            "tx_id": int(item["tx_id"]),
            "score": float(item["score"]),
            "label": str(item.get("label", "unknown")),
        }
        for rank, item in enumerate(opened, start=1)
    ]

    return {
        "k": k,
        "total_alerts": len(ordered),
        "reviewed": reviewed,
        "illicit": illicit,
        "licit": licit,
        "unknown": unknown,
        "illicit_total": illicit_total_int,
        "missed_illicit": missed_illicit,
        "below_budget": reviewed < k,
        "items": items,
    }


def build_queue_stacked_figure(
    step_summaries: list[dict[str, Any]],
    *,
    k: int,
    drift_step: int = 43,
) -> go.Figure:
    """Build a 15-step stacked bar chart of opened alerts (illicit, licit, unknown).

    Uses both the existing color palette and distinct overlay fill patterns so the
    three segments remain distinguishable without relying on color alone.
    """
    rows = sorted(step_summaries or [], key=lambda r: int(r["time_step"]))
    if not rows:
        return _empty_figure(
            "Kết quả mở hàng đợi theo time step",
            "Chưa có dữ liệu hàng đợi để hiển thị.",
        )

    xs = [int(r["time_step"]) for r in rows]
    x_range = _drift_x_range(rows)

    def _build_hovers(segment_name: str, key: str) -> list[str]:
        hovers: list[str] = []
        for row in rows:
            step = int(row["time_step"])
            reviewed = int(row.get("reviewed", 0))
            illicit = int(row.get("illicit", 0))
            licit = int(row.get("licit", 0))
            unknown = int(row.get("unknown", 0))
            seg_val = int(row.get(key, 0))
            lines = [
                f"<b>Bước {step}</b> — {segment_name}: {format_int(seg_val)}",
                f"Đã mở: {format_int(reviewed)} / {format_int(k)}",
                f"Bất hợp pháp: {format_int(illicit)}",
                f"Hợp pháp: {format_int(licit)}",
                f"Chưa rõ: {format_int(unknown)}",
            ]
            if row.get("missed_illicit") is not None:
                lines.append(
                    f"Bất hợp pháp ngoài danh sách: {format_int(row['missed_illicit'])}"
                )
            hovers.append("<br>".join(lines))
        return hovers

    segments = [
        (
            "Bất hợp pháp",
            "illicit",
            dict(
                color=COLOR_RED,
                pattern=dict(shape=""),
                line=dict(color="#ffffff", width=0.6),
            ),
        ),
        (
            "Hợp pháp",
            "licit",
            dict(
                color=COLOR_BLUE,
                pattern=dict(
                    shape="/",
                    fillmode="overlay",
                    fgcolor="rgba(255,255,255,0.55)",
                    size=8,
                ),
                line=dict(color="#ffffff", width=0.6),
            ),
        ),
        (
            "Chưa rõ",
            "unknown",
            dict(
                color=COLOR_NEUTRAL,
                pattern=dict(
                    shape=".",
                    fillmode="overlay",
                    fgcolor="rgba(255,255,255,0.55)",
                    size=8,
                ),
                line=dict(color="#ffffff", width=0.6),
            ),
        ),
    ]

    fig = go.Figure()
    for label, key, marker_style in segments:
        fig.add_trace(
            go.Bar(
                x=xs,
                y=[int(r.get(key, 0)) for r in rows],
                name=label,
                marker=marker_style,
                hovertext=_build_hovers(label, key),
                hoverinfo="text",
            )
        )

    _add_drift_vline(fig, drift_step)

    fig.update_layout(
        title=dict(
            text=f"Kết quả mở hàng đợi theo time step (ngân sách K = {format_int(k)})",
            y=0.97,
            yanchor="top",
        ),
        barmode="stack",
        xaxis_title="Time step",
        yaxis_title="Số giao dịch được mở",
        xaxis=dict(range=x_range, dtick=1),
        yaxis=dict(rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=380,
        margin=dict(l=65, r=25, t=85, b=45),
    )
    return fig


def summarize_drift(drift_data: dict[str, Any]) -> dict[str, Any]:
    """Compute pre- and post-drift AP and local-feature PSI summaries from API data."""
    drift_step = int(drift_data.get("drift_step", 43))
    steps = list(drift_data.get("steps") or [])
    before = [s for s in steps if int(s["time_step"]) < drift_step]
    from_step = [s for s in steps if int(s["time_step"]) >= drift_step]

    ap_before = _mean_valid(before, "average_precision")
    ap_from = _mean_valid(from_step, "average_precision")
    psi_local_before = _mean_valid(before, "psi_local")
    psi_local_from = _mean_valid(from_step, "psi_local")

    ap_dropped_over_half = (
        ap_before is not None
        and ap_before > 0
        and ap_from is not None
        and ap_from < 0.5 * ap_before
    )
    psi_change_ratio = (
        abs(psi_local_from - psi_local_before) / psi_local_before
        if (
            psi_local_before is not None
            and psi_local_before > 0
            and psi_local_from is not None
        )
        else None
    )
    psi_insufficient = (
        ap_dropped_over_half
        and psi_change_ratio is not None
        and psi_change_ratio < 0.10
    )

    return {
        "drift_step": drift_step,
        "ap_before": ap_before,
        "ap_from": ap_from,
        "psi_local_before": psi_local_before,
        "psi_local_from": psi_local_from,
        "psi_change_ratio": psi_change_ratio,
        "psi_insufficient": psi_insufficient,
    }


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
            x_tip = x0 + 0.82 * (x1 - x0)
            y_tip = y0 + 0.82 * (y1 - y0)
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
                    arrowhead=2,
                    arrowsize=1.8,
                    arrowwidth=2.2,
                    arrowcolor=COLOR_ARROW,
                    opacity=0.95,
                )
            )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            name="Dòng tiền",
            line=dict(color=COLOR_EDGE, width=1.8),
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
            "#f8fafc",
            2.0,
            [n for n in nodes if n["tx_id"] == center],
        ),
        (
            "Cảnh báo",
            "diamond",
            COLOR_RED,
            14,
            "#fecaca",
            1.4,
            [n for n in nodes if n["tx_id"] != center and bool(n.get("alert"))],
        ),
        (
            "Giao dịch thường",
            "circle",
            COLOR_BLUE,
            11,
            "#bfdbfe",
            1.2,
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
        title=dict(
            text=f"Mạng lưới dòng tiền quanh giao dịch {center}{suffix}",
            y=0.97,
            yanchor="top",
        ),
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=460,
        margin=dict(l=20, r=20, t=85, b=20),
    )
    return fig


def build_evaluation_ap_figure(
    evaluation_data: dict[str, Any],
    selected_run: str | None = None,
    include_auxiliary: bool = False,
) -> go.Figure:
    """Horizontal dumbbell plot of validation vs test AP sorted by test AP (highest on top)."""
    raw_runs = list(evaluation_data.get("runs") or [])
    if not include_auxiliary:
        runs = [
            item
            for item in raw_runs
            if not is_auxiliary_run(str(item["run"]))
            or (selected_run is not None and str(item["run"]) == selected_run)
        ]
    else:
        runs = raw_runs

    if not runs:
        return _empty_figure(
            "Average Precision trên validation và test",
            "Chưa có dữ liệu đánh giá mô hình.",
        )

    records: list[dict[str, Any]] = []
    for item in runs:
        run_id = str(item["run"])
        is_sel = selected_run is not None and run_id == selected_run
        val_ap = (item.get("val") or {}).get("average_precision") or {}
        test_ap = (item.get("test") or {}).get("average_precision") or {}
        val_mean = _clean_number(val_ap.get("mean"))
        val_std = _clean_number(val_ap.get("std"))
        test_mean = _clean_number(test_ap.get("mean"))
        test_std = _clean_number(test_ap.get("std"))
        base_label = format_run_label(run_id)
        records.append(
            {
                "run": run_id,
                "label": f"★ {base_label}" if is_sel else base_label,
                "is_selected": is_sel,
                "val_mean": val_mean,
                "val_std": val_std,
                "test_mean": test_mean,
                "test_std": test_std,
            }
        )

    # Sort ascending so the highest test AP renders at the top of the categorical y-axis.
    records.sort(
        key=lambda r: (
            r["test_mean"] is not None,
            r["test_mean"] if r["test_mean"] is not None else -1.0,
            r["val_mean"] if r["val_mean"] is not None else -1.0,
            r["run"],
        )
    )

    labels = [r["label"] for r in records]
    val_means = [r["val_mean"] for r in records]
    val_stds = [r["val_std"] for r in records]
    test_means = [r["test_mean"] for r in records]
    test_stds = [r["test_std"] for r in records]
    selected_flags = [r["is_selected"] for r in records]

    # Thin horizontal connecting segments between validation and test AP per model.
    link_x: list[float | None] = []
    link_y: list[str | None] = []
    for rec in records:
        if rec["val_mean"] is not None and rec["test_mean"] is not None:
            link_x.extend([rec["val_mean"], rec["test_mean"], None])
            link_y.extend([rec["label"], rec["label"], None])

    sizes = [13 if sel else 9 for sel in selected_flags]
    border_colors = [COLOR_ORANGE if sel else "rgba(0,0,0,0)" for sel in selected_flags]
    border_widths = [2.5 if sel else 0 for sel in selected_flags]

    val_err = (
        dict(type="data", array=val_stds, color=COLOR_BLUE, thickness=1.5, visible=True)
        if any(s is not None for s in val_stds)
        else None
    )
    test_err = (
        dict(type="data", array=test_stds, color=COLOR_GREEN, thickness=1.5, visible=True)
        if any(s is not None for s in test_stds)
        else None
    )

    fig = go.Figure()
    if link_x:
        fig.add_trace(
            go.Scatter(
                x=link_x,
                y=link_y,
                mode="lines",
                name="Chênh lệch val–test",
                line=dict(color=COLOR_EDGE, width=1.6),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            name="Validation (bước 30–34)",
            x=val_means,
            y=labels,
            mode="markers",
            error_x=val_err,
            marker=dict(
                color=COLOR_BLUE,
                size=sizes,
                line=dict(color=border_colors, width=border_widths),
            ),
            hovertemplate="%{y}<br>Validation AP: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Test (bước 35–49)",
            x=test_means,
            y=labels,
            mode="markers",
            error_x=test_err,
            marker=dict(
                color=COLOR_GREEN,
                size=sizes,
                line=dict(color=border_colors, width=border_widths),
            ),
            hovertemplate="%{y}<br>Test AP: %{x:.4f}<extra></extra>",
        )
    )

    for idx, rec in enumerate(records):
        if not rec["is_selected"]:
            continue
        fig.add_hrect(
            y0=idx - 0.42,
            y1=idx + 0.42,
            fillcolor=COLOR_ORANGE,
            opacity=0.14,
            line_width=0,
        )
        fig.add_annotation(
            x=1.02,
            y=rec["label"],
            xref="x",
            yref="y",
            text="Đang phục vụ",
            showarrow=False,
            xanchor="left",
            font=dict(color=COLOR_ORANGE, size=11),
        )

    fig.update_layout(
        title=dict(
            text="So sánh Average Precision (AP) trên validation và test",
            y=0.98,
            yanchor="top",
        ),
        xaxis_title="Average Precision (tỷ lệ 0–1)",
        yaxis_title="",
        xaxis=dict(range=[0, 1.15]),
        yaxis=dict(categoryorder="array", categoryarray=labels),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        height=max(360, 34 * len(records) + 140),
        margin=dict(l=300, r=30, t=95, b=55),
    )
    return fig


def build_comparisons_figure(
    comparisons: list[dict[str, Any]],
    metric: str = "average_precision",
    period: str = "all",
) -> go.Figure:
    """Plot paired model differences for one period with 95% CIs and solid/hollow markers."""
    metric_label = METRIC_LABELS.get(metric, metric)
    period_label, period_color = PERIOD_STYLES.get(period, (period, COLOR_BLUE))
    filtered = [
        row
        for row in (comparisons or [])
        if row.get("metric", metric) == metric
        and str(row.get("period", "all")) == period
    ]
    if not filtered:
        return _empty_figure(
            f"So sánh theo cặp — {metric_label} ({period_label})",
            "Không có dữ liệu cặp so sánh cho lựa chọn này.",
        )

    row_names = [str(row.get("name", "")) for row in filtered]
    sig_y: list[str] = []
    sig_x: list[float | None] = []
    sig_plus: list[float | None] = []
    sig_minus: list[float | None] = []
    sig_hover: list[str] = []

    ns_y: list[str] = []
    ns_x: list[float | None] = []
    ns_plus: list[float | None] = []
    ns_minus: list[float | None] = []
    ns_hover: list[str] = []

    for row in filtered:
        name = str(row.get("name", ""))
        run_a = str(row.get("a", ""))
        run_b = str(row.get("b", ""))
        diff = _clean_number(row.get("difference"))
        low = _clean_number(row.get("low"))
        high = _clean_number(row.get("high"))
        err_plus = (high - diff) if (diff is not None and high is not None) else None
        err_minus = (diff - low) if (diff is not None and low is not None) else None

        hover = (
            f"<b>{name}</b><br>"
            f"Mô hình A: {format_run_label(run_a)}<br>"
            f"Mô hình B: {format_run_label(run_b)}<br>"
            f"Giai đoạn: {period_label}<br>"
            f"Hiệu số (A − B): {_fmt_number(diff, signed=True)}<br>"
            f"Khoảng tin cậy 95%: [{_fmt_number(low, signed=True)}, {_fmt_number(high, signed=True)}]"
        )

        # Solid dot when 95% CI excludes 0; hollow dot when 95% CI includes 0 (or is undefined).
        ci_excludes_zero = low is not None and high is not None and (low > 0 or high < 0)
        if ci_excludes_zero:
            sig_y.append(name)
            sig_x.append(diff)
            sig_plus.append(err_plus)
            sig_minus.append(err_minus)
            sig_hover.append(hover)
        else:
            ns_y.append(name)
            ns_x.append(diff)
            ns_plus.append(err_plus)
            ns_minus.append(err_minus)
            ns_hover.append(hover)

    fig = go.Figure()
    if sig_y:
        fig.add_trace(
            go.Scatter(
                x=sig_x,
                y=sig_y,
                mode="markers",
                name="KTC không chứa 0 (khác biệt rõ rệt)",
                marker=dict(
                    symbol="circle",
                    color=period_color,
                    size=10,
                    line=dict(color=period_color, width=1.5),
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=sig_plus,
                    arrayminus=sig_minus,
                    color=period_color,
                    thickness=1.6,
                    visible=True,
                ),
                hovertext=sig_hover,
                hoverinfo="text",
            )
        )
    if ns_y:
        fig.add_trace(
            go.Scatter(
                x=ns_x,
                y=ns_y,
                mode="markers",
                name="KTC chứa 0 (chưa đủ bằng chứng)",
                marker=dict(
                    symbol="circle-open",
                    color=period_color,
                    size=10,
                    line=dict(color=period_color, width=2.2),
                ),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=ns_plus,
                    arrayminus=ns_minus,
                    color=period_color,
                    thickness=1.6,
                    visible=True,
                ),
                hovertext=ns_hover,
                hoverinfo="text",
            )
        )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLOR_NEUTRAL,
        line_width=1.5,
    )

    fig.update_layout(
        title=dict(
            text=f"So sánh theo cặp — {metric_label} ({period_label})",
            y=0.97,
            yanchor="top",
        ),
        xaxis_title=f"Chênh lệch {metric_label} (A − B, khoảng tin cậy 95%)",
        yaxis_title="",
        yaxis=dict(categoryorder="array", categoryarray=list(reversed(row_names))),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=max(260, 40 * len(filtered) + 120),
        margin=dict(l=260, r=30, t=100, b=55),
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
        title=dict(
            text="Hiệu năng mô hình được chọn (AP và F1) theo time step",
            y=0.97,
            yanchor="top",
        ),
        xaxis_title="Time step",
        yaxis_title="Giá trị chỉ số (tỷ lệ 0–1)",
        xaxis=dict(range=x_range, dtick=1),
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=360,
        margin=dict(l=65, r=25, t=85, b=45),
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
    hovers = [
        f"Bước {step}<br>Số giao dịch illicit: "
        f"{format_int(val) if val is not None else 'Không xác định'}"
        for step, val in zip(xs, illicit_counts)
    ]
    x_range = _drift_x_range(steps)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=xs,
            y=illicit_counts,
            name="Giao dịch bất hợp pháp (illicit)",
            marker=dict(color=COLOR_RED),
            hovertext=hovers,
            hoverinfo="text",
        )
    )
    _add_drift_vline(fig, drift_step)

    fig.update_layout(
        title=dict(
            text="Số lượng giao dịch bất hợp pháp (illicit) theo time step",
            y=0.97,
            yanchor="top",
        ),
        xaxis_title="Time step",
        yaxis_title="Số giao dịch bất hợp pháp (giao dịch)",
        xaxis=dict(range=x_range, dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=300,
        margin=dict(l=65, r=25, t=80, b=45),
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
        title=dict(
            text="Chỉ số dịch chuyển phân phối (PSI) theo time step",
            y=0.97,
            yanchor="top",
        ),
        xaxis_title="Time step",
        yaxis_title="PSI trung bình (không đơn vị)",
        xaxis=dict(range=x_range, dtick=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=320,
        margin=dict(l=65, r=25, t=80, b=45),
    )
    return fig


def build_related_flow_figure(
    transaction: dict[str, Any], seed: int = 42
) -> go.Figure:
    """Build a directed account cash-flow graph around a live transaction and its prior 72h related flows."""
    if not transaction:
        return _empty_figure(
            "Dòng tiền liên quan",
            "Không có dữ liệu giao dịch để hiển thị.",
        )

    tx_id = transaction.get("tx_id")
    current_src = f"{transaction['from_bank']}:{transaction['from_account']}"
    current_dst = f"{transaction['to_bank']}:{transaction['to_account']}"
    related = list(transaction.get("related") or [])

    graph = nx.DiGraph()
    graph.add_node(current_src)
    graph.add_node(current_dst)
    graph.add_edge(current_src, current_dst)

    seen_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    late_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    in_counts: dict[str, int] = {}
    out_counts: dict[str, int] = {}
    late_count = 0
    for item in related:
        src = str(item["src"])
        dst = str(item["dst"])
        graph.add_node(src)
        graph.add_node(dst)
        graph.add_edge(src, dst)
        if item.get("seen_by_model") is False:
            late_by_pair.setdefault((src, dst), []).append(item)
            late_count += 1
        else:
            seen_by_pair.setdefault((src, dst), []).append(item)
        out_counts[src] = out_counts.get(src, 0) + 1
        in_counts[dst] = in_counts.get(dst, 0) + 1
    related_by_pair = set(seen_by_pair) | set(late_by_pair)

    nodes = list(graph.nodes)
    if len(nodes) == 1:
        pos = {nodes[0]: (0.0, 0.0)}
    elif len(nodes) == 2:
        pos = {current_src: (-1.0, 0.0), current_dst: (1.0, 0.0)}
    else:
        pos = nx.spring_layout(graph, seed=seed)

    fig = go.Figure()
    annotations: list[dict[str, Any]] = []

    # 1. Prior related flows (72h before scoring moment), split into seen vs late arrivals.
    def _add_related_group(
        by_pair: dict[tuple[str, str], list[dict[str, Any]]],
        *,
        is_late: bool,
    ) -> None:
        edge_x: list[float | None] = []
        edge_y: list[float | None] = []
        mid_x: list[float] = []
        mid_y: list[float] = []
        mid_hover: list[str] = []
        mid_text: list[str] = []

        for (src, dst), items in by_pair.items():
            x0, y0 = float(pos[src][0]), float(pos[src][1])
            x1, y1 = float(pos[dst][0]), float(pos[dst][1])
            latest = items[0]
            scores = [_clean_number(it.get("score")) for it in items]
            valid_scores = [s for s in scores if s is not None]
            max_score_txt = _fmt_number(max(valid_scores)) if valid_scores else "Lịch sử (chưa chấm)"
            if is_late:
                status_txt = "Tới trễ (mô hình chưa thấy lúc chấm)"
                header = "Dòng tiền tới trễ — mô hình chưa thấy lúc chấm"
            elif any("seen_by_model" in it and it.get("seen_by_model") is None for it in items):
                status_txt = "Không rõ thứ tự nhận"
                header = "Dòng tiền liên quan"
            else:
                status_txt = "Đã có lúc chấm"
                header = "Dòng tiền liên quan"
            hover = (
                f"<b>{header}</b><br>"
                f"Trạng thái lúc chấm: {status_txt}<br>"
                f"Từ: {src}<br>"
                f"Đến: {dst}<br>"
                f"Số giao dịch (72 giờ trước): {format_int(len(items))}<br>"
                f"Gần nhất: mã {latest.get('tx_id')} lúc {latest.get('timestamp')}<br>"
                f"Điểm cao nhất: {max_score_txt}"
            )
            if src == dst:
                mid_x.append(x0)
                mid_y.append(y0 + (0.20 if is_late else 0.12))
                mid_hover.append(hover)
                mid_text.append("Tới trễ" if is_late else "")
                continue

            dx, dy = x1 - x0, y1 - y0
            length = math.hypot(dx, dy) or 1.0
            offset = -0.05 if (is_late and (src, dst) in seen_by_pair) else 0.0
            nx_vec, ny_vec = -dy / length * offset, dx / length * offset
            sx0, sy0 = x0 + nx_vec, y0 + ny_vec
            sx1, sy1 = x1 + nx_vec, y1 + ny_vec

            edge_x.extend([sx0, sx1, None])
            edge_y.extend([sy0, sy1, None])
            mid_x.append((sx0 + sx1) / 2.0)
            mid_y.append((sy0 + sy1) / 2.0)
            mid_hover.append(hover)
            mid_text.append("Tới trễ" if is_late else "")

            x_tip = sx0 + 0.80 * (sx1 - sx0)
            y_tip = sy0 + 0.80 * (sy1 - sy0)
            annotations.append(
                dict(
                    x=x_tip,
                    y=y_tip,
                    ax=sx0,
                    ay=sy0,
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1.4,
                    arrowwidth=1.6,
                    arrowcolor=COLOR_NEUTRAL if is_late else COLOR_EDGE,
                    opacity=0.85,
                )
            )

        if edge_x:
            line_style = (
                dict(color=COLOR_NEUTRAL, width=2.0, dash="dash")
                if is_late
                else dict(color=COLOR_EDGE, width=1.8)
            )
            fig.add_trace(
                go.Scatter(
                    x=edge_x,
                    y=edge_y,
                    mode="lines",
                    name=(
                        "Tới trễ — mô hình chưa thấy lúc chấm"
                        if is_late
                        else "Dòng tiền liên quan (72 giờ trước)"
                    ),
                    line=line_style,
                    hoverinfo="skip",
                )
            )
        if mid_x:
            if is_late:
                fig.add_trace(
                    go.Scatter(
                        x=mid_x,
                        y=mid_y,
                        mode="markers+text",
                        name="Nhãn giao dịch tới trễ",
                        text=mid_text,
                        textposition="bottom center",
                        textfont=dict(size=11, color=COLOR_NEUTRAL),
                        marker=dict(symbol="x", size=9, color=COLOR_NEUTRAL, opacity=0.9),
                        hovertext=mid_hover,
                        hoverinfo="text",
                        showlegend=False,
                    )
                )
            else:
                fig.add_trace(
                    go.Scatter(
                        x=mid_x,
                        y=mid_y,
                        mode="markers",
                        name="Chi tiết dòng tiền liên quan",
                        marker=dict(size=8, color=COLOR_EDGE, opacity=0.45),
                        hovertext=mid_hover,
                        hoverinfo="text",
                        showlegend=False,
                    )
                )

    _add_related_group(seen_by_pair, is_late=False)
    _add_related_group(late_by_pair, is_late=True)

    # 2. Currently inspected transaction highlighted distinctly in orange.
    cx0, cy0 = float(pos[current_src][0]), float(pos[current_src][1])
    cx1, cy1 = float(pos[current_dst][0]), float(pos[current_dst][1])
    amount_val = _clean_number(transaction.get("amount_paid"))
    amount_txt = (
        f"{amount_val:,.2f} {transaction.get('payment_currency', '')}".strip()
        if amount_val is not None
        else "Không rõ"
    )
    current_hover = (
        f"<b>Giao dịch đang xem (mã {tx_id})</b><br>"
        f"Từ: {current_src}<br>"
        f"Đến: {current_dst}<br>"
        f"Số tiền: {amount_txt}<br>"
        f"Điểm rủi ro: {_fmt_number(_clean_number(transaction.get('score')))}<br>"
        f"Thời gian: {transaction.get('timestamp', '')}"
    )
    if current_src != current_dst:
        # Offset slightly when a prior related edge already shares the exact same direction.
        dx, dy = cx1 - cx0, cy1 - cy0
        length = math.hypot(dx, dy) or 1.0
        has_overlap = (current_src, current_dst) in related_by_pair
        offset = 0.06 if has_overlap else 0.0
        nx_vec, ny_vec = -dy / length * offset, dx / length * offset
        sx0, sy0 = cx0 + nx_vec, cy0 + ny_vec
        sx1, sy1 = cx1 + nx_vec, cy1 + ny_vec
        fig.add_trace(
            go.Scatter(
                x=[sx0, sx1],
                y=[sy0, sy1],
                mode="lines",
                name="Giao dịch đang xem",
                line=dict(color=COLOR_ORANGE, width=3.4),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[(sx0 + sx1) / 2.0],
                y=[(sy0 + sy1) / 2.0],
                mode="markers",
                name="Tâm giao dịch đang xem",
                marker=dict(
                    symbol="star",
                    size=14,
                    color=COLOR_ORANGE,
                    line=dict(color="#ffffff", width=1.2),
                ),
                hovertext=[current_hover],
                hoverinfo="text",
                showlegend=False,
            )
        )
        annotations.append(
            dict(
                x=sx0 + 0.82 * (sx1 - sx0),
                y=sy0 + 0.82 * (sy1 - sy0),
                ax=sx0,
                ay=sy0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.8,
                arrowwidth=2.8,
                arrowcolor=COLOR_ORANGE,
                opacity=1.0,
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[cx0],
                y=[cy0],
                mode="markers",
                name="Giao dịch đang xem",
                marker=dict(
                    symbol="star",
                    size=22,
                    color=COLOR_ORANGE,
                    line=dict(color="#ffffff", width=1.5),
                ),
                hovertext=[current_hover + "<br><i>(Tự chuyển trong cùng tài khoản)</i>"],
                hoverinfo="text",
            )
        )

    # 3. Account nodes split into inspected accounts vs neighboring accounts.
    if current_src == current_dst:
        node_groups = [
            (
                "Tài khoản đang xem (tự chuyển)",
                "diamond",
                COLOR_ORANGE,
                16,
                [current_src],
            ),
            (
                "Tài khoản liên quan",
                "circle",
                COLOR_NEUTRAL,
                11,
                [n for n in nodes if n != current_src],
            ),
        ]
    else:
        node_groups = [
            ("Bên gửi (đang xem)", "square", COLOR_ORANGE, 15, [current_src]),
            ("Bên nhận (đang xem)", "diamond", COLOR_BLUE, 15, [current_dst]),
            (
                "Tài khoản liên quan",
                "circle",
                COLOR_NEUTRAL,
                11,
                [n for n in nodes if n not in (current_src, current_dst)],
            ),
        ]

    for name, symbol, color, size, group in node_groups:
        if not group:
            continue
        xs = [float(pos[n][0]) for n in group]
        ys = [float(pos[n][1]) for n in group]
        hovers = [
            f"<b>Tài khoản {n}</b><br>"
            f"Vai trò: {name}<br>"
            f"Giao dịch chuyển đi (72 giờ trước): {format_int(out_counts.get(n, 0))}<br>"
            f"Giao dịch nhận vào (72 giờ trước): {format_int(in_counts.get(n, 0))}"
            for n in group
        ]
        show_text = name != "Tài khoản liên quan" or len(nodes) <= 10
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text" if show_text else "markers",
                name=name,
                text=group if show_text else None,
                textposition="top center",
                hovertext=hovers,
                hoverinfo="text",
                marker=dict(
                    symbol=symbol,
                    color=color,
                    size=size,
                    line=dict(color="#ffffff", width=1.4),
                ),
            )
        )

    if related:
        late_note = (
            f", gồm {format_int(late_count)} tới trễ — mô hình chưa thấy lúc chấm"
            if late_count
            else ""
        )
        subtitle = (
            f"Dòng tiền quanh giao dịch {tx_id} "
            f"({format_int(len(related))} giao dịch liên quan trong 72 giờ trước{late_note})"
        )
    else:
        subtitle = f"Dòng tiền giao dịch {tx_id} (chưa có giao dịch liên quan trong 72 giờ trước)"
    fig.update_layout(
        title=dict(text=subtitle, y=0.97, yanchor="top"),
        annotations=annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=440,
        margin=dict(l=20, r=20, t=85, b=20),
    )
    return fig

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_DASHBOARD_DIR = str(Path(__file__).resolve().parent)
if _DASHBOARD_DIR not in sys.path:
    sys.path.insert(0, _DASHBOARD_DIR)

from casework import DEFAULT_CASEWORK_DAY, render_casework_page
from charts import (
    DEFAULT_QUEUE_K,
    LABEL_VI,
    METRIC_LABELS,
    PERIOD_LABELS,
    QUEUE_BUDGETS,
    QUEUE_LABEL_VI,
    build_comparisons_figure,
    build_drift_illicit_figure,
    build_drift_metrics_figure,
    build_drift_psi_figure,
    build_evaluation_ap_figure,
    build_queue_stacked_figure,
    build_transaction_graph_figure,
    format_int,
    format_run_label,
    summarize_drift,
    summarize_queue,
)
from client import (
    DEFAULT_API_URL,
    ApiError,
    ApiHttpError,
    ApiUnavailableError,
    FinGuardClient,
)

MIN_STEP = 35
MAX_STEP = 49
ALL_STEPS = tuple(range(MIN_STEP, MAX_STEP + 1))
ALERT_PAGE_SIZE = 500


def _get_client() -> Any:
    if "api_client" not in st.session_state:
        st.session_state["api_client"] = FinGuardClient()
    return st.session_state["api_client"]


def _get_drift_data(api: Any) -> dict[str, Any]:
    """Fetch /drift at most once per session and cache both payload and drift_step."""
    if "drift_data" not in st.session_state:
        data = api.drift()
        st.session_state["drift_data"] = data
        st.session_state["drift_step"] = int(data.get("drift_step", 43))
    return st.session_state["drift_data"]


def _get_drift_step(api: Any) -> int:
    if "drift_step" not in st.session_state:
        _get_drift_data(api)
    return int(st.session_state["drift_step"])


def _get_snapshot(api: Any, step: int) -> dict[str, Any]:
    """Fetch /snapshots/{step} at most once per session."""
    cache = st.session_state.setdefault("snapshots_by_step", {})
    if step not in cache:
        cache[step] = api.snapshot(step)
    return cache[step]


def _fetch_all_alerts(api: Any, step: int) -> list[dict[str, Any]]:
    """Fetch all alerts for a time step at most once per session."""
    cache = st.session_state.setdefault("alerts_by_step", {})
    if step in cache:
        return cache[step]

    items: list[dict[str, Any]] = []
    offset = 0
    while True:
        page = api.snapshot_alerts(step, limit=ALERT_PAGE_SIZE, offset=offset)
        batch = list(page.get("items") or [])
        items.extend(batch)
        total = int(page.get("total", len(items)))
        if not batch or len(items) >= total:
            break
        offset += len(batch)
    items.sort(key=lambda row: (-float(row["score"]), int(row["tx_id"])))
    cache[step] = items
    return items


def _selected_row_indices(event: Any) -> list[int]:
    if event is None:
        return []
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return []
    rows = getattr(selection, "rows", None)
    if rows is None and isinstance(selection, dict):
        rows = selection.get("rows")
    return list(rows) if rows else []


def _fmt_metric(value: float | None) -> str:
    return "Không xác định" if value is None else f"{value:.3f}"


def _render_api_unavailable(api_url: str, reason: str) -> None:
    st.error("Không thể kết nối tới FinGuard API. Vui lòng khởi động API trước khi dùng dashboard.")
    st.markdown(f"**Địa chỉ API hiện tại (`FINGUARD_API_URL`):** `{api_url}`")
    if reason:
        st.caption(f"Chi tiết: {reason}")
    st.subheader("Hướng dẫn khởi động API")
    st.markdown("Cách 1 — chạy cùng lúc API và dashboard bằng Docker Compose:")
    st.code("docker compose up --build", language="bash")
    st.markdown("Cách 2 — chạy API trực tiếp từ thư mục gốc dự án:")
    st.code(
        "uvicorn finguard.api.app:app --host 127.0.0.1 --port 8000",
        language="bash",
    )
    st.markdown(
        "Nếu API chạy ở địa chỉ khác, thiết lập biến môi trường `FINGUARD_API_URL` "
        "rồi tải lại trang."
    )


def _render_replay_page(api: Any) -> None:
    st.header("Phát lại giao dịch theo thời gian")

    st.session_state.setdefault("playing", False)
    st.session_state.setdefault("advance_step", False)
    st.session_state.setdefault("reset_step", False)

    if st.session_state["reset_step"]:
        st.session_state["reset_step"] = False
        st.session_state["time_step"] = MIN_STEP
    elif st.session_state["advance_step"]:
        st.session_state["advance_step"] = False
        if st.session_state["time_step"] < MAX_STEP:
            st.session_state["time_step"] += 1
        else:
            st.session_state["playing"] = False

    ctrl_slider, ctrl_play, ctrl_stop = st.columns([6, 1, 1], vertical_alignment="bottom")
    with ctrl_slider:
        step = st.slider(
            "Chọn time step (35–49)",
            min_value=MIN_STEP,
            max_value=MAX_STEP,
            key="time_step",
        )
    with ctrl_play:
        if st.button("Phát", key="play_btn", disabled=st.session_state["playing"]):
            st.session_state["playing"] = True
            if step >= MAX_STEP:
                st.session_state["reset_step"] = True
            st.rerun()
    with ctrl_stop:
        if st.button("Dừng", key="stop_btn", disabled=not st.session_state["playing"]):
            st.session_state["playing"] = False
            st.session_state["advance_step"] = False
            st.rerun()

    drift_step = _get_drift_step(api)
    snapshot = _get_snapshot(api, step)
    alerts = _fetch_all_alerts(api, step)

    true_alerts = sum(1 for item in alerts if item.get("label") == "illicit")
    false_alerts = sum(1 for item in alerts if item.get("label") == "licit")
    unknown_alerts = sum(1 for item in alerts if item.get("label") == "unknown")
    total_illicit = int((snapshot.get("labels") or {}).get("illicit", 0))

    if step >= drift_step:
        st.warning(
            f"Mô hình không còn đáng tin ở giai đoạn từ bước {drift_step} trở đi: "
            f"bước {step} chỉ bắt được {format_int(true_alerts)} / {format_int(total_illicit)} "
            "giao dịch bất hợp pháp."
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Số giao dịch", format_int(snapshot["transactions"]))
    m2.metric("Số cảnh báo", format_int(snapshot["alerts"]))
    m3.metric(
        "Cảnh báo đúng (illicit)",
        f"{format_int(true_alerts)} / {format_int(total_illicit)}",
    )
    m4.metric("Cảnh báo sai (licit)", format_int(false_alerts))
    m5.metric("Chưa có nhãn (unknown)", format_int(unknown_alerts))

    st.caption(
        "Lưu ý: Cột nhãn (bất hợp pháp / hợp pháp / chưa có nhãn) chỉ xuất hiện để đối chiếu "
        "vì đây là dữ liệu lịch sử Elliptic Bitcoin; khi vận hành thực tế nhãn này chưa có "
        "tại thời điểm phát cảnh báo."
    )

    if not alerts:
        st.info(f"Không có cảnh báo nào tại time step {step}.")
    else:
        st.subheader(f"Danh sách cảnh báo tại bước {step} (điểm giảm dần)")
        alerts_df = pd.DataFrame(
            [
                {
                    "Mã giao dịch (tx_id)": int(item["tx_id"]),
                    "Điểm rủi ro": round(float(item["score"]), 4),
                    "Nhãn lịch sử": LABEL_VI.get(
                        str(item.get("label", "unknown")),
                        str(item.get("label", "unknown")),
                    ),
                }
                for item in alerts
            ]
        )
        event = st.dataframe(
            alerts_df,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key=f"alerts_table_{step}",
        )

        tx_ids = [int(item["tx_id"]) for item in alerts]
        selected_rows = _selected_row_indices(event)
        if selected_rows:
            row_idx = selected_rows[0]
            if 0 <= row_idx < len(tx_ids):
                marker = (step, row_idx)
                if marker != st.session_state.get("_last_table_selection"):
                    st.session_state["_last_table_selection"] = marker
                    st.session_state["selected_tx_id"] = tx_ids[row_idx]

        if st.session_state.get("selected_tx_id") not in tx_ids:
            st.session_state["selected_tx_id"] = tx_ids[0]

        sel_col, hops_col, limit_col = st.columns([2, 1, 1])
        with sel_col:
            selected_tx_id = st.selectbox(
                "Chọn giao dịch cảnh báo để xem chi tiết",
                options=tx_ids,
                key="selected_tx_id",
            )
        with hops_col:
            hops = st.slider(
                "Số bước mạng lưới (hops)",
                min_value=1,
                max_value=3,
                value=1,
                key="graph_hops",
            )
        with limit_col:
            limit = st.slider(
                "Giới hạn số nút",
                min_value=10,
                max_value=500,
                value=100,
                step=10,
                key="graph_limit",
            )

        tx_info = api.transaction(selected_tx_id)
        risk = api.transaction_risk(selected_tx_id)
        graph = api.transaction_graph(selected_tx_id, hops=hops, limit=limit)

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Điểm rủi ro", f"{float(risk['score']):.4f}")
        d2.metric("Ngưỡng cảnh báo", f"{float(risk['threshold']):.4f}")
        d3.metric("Trạng thái", "Cảnh báo" if risk.get("alert") else "Bình thường")
        d4.metric(
            "Bậc vào / ra",
            f"{format_int(tx_info['in_degree'])} / {format_int(tx_info['out_degree'])}",
        )

        st.plotly_chart(build_transaction_graph_figure(graph), width="stretch")

    if st.session_state["playing"]:
        if step < MAX_STEP:
            time.sleep(float(st.session_state.get("play_interval", 1.0)))
            st.session_state["advance_step"] = True
            st.rerun()
        else:
            st.session_state["playing"] = False
            st.rerun()


def _render_queue_page(api: Any) -> None:
    st.header("Hàng đợi điều tra")

    ctrl_step, ctrl_k = st.columns([3, 2], vertical_alignment="bottom")
    with ctrl_step:
        step = st.slider(
            "Chọn time step (35–49)",
            min_value=MIN_STEP,
            max_value=MAX_STEP,
            key="time_step",
        )
    with ctrl_k:
        k = int(
            st.radio(
                "Ngân sách mở mỗi bước (K)",
                options=list(QUEUE_BUDGETS),
                horizontal=True,
                key="queue_k",
            )
        )

    drift_step = _get_drift_step(api)
    step_summaries: list[dict[str, Any]] = []
    current_summary: dict[str, Any] | None = None

    for s in ALL_STEPS:
        snapshot = _get_snapshot(api, s)
        alerts = _fetch_all_alerts(api, s)
        illicit_total = int((snapshot.get("labels") or {}).get("illicit", 0))
        summary = summarize_queue(alerts, k, illicit_total)
        row = {"time_step": s, **summary}
        step_summaries.append(row)
        if s == step:
            current_summary = summary

    assert current_summary is not None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Đã mở", format_int(current_summary["reviewed"]))
    m2.metric("Xác nhận bất hợp pháp", format_int(current_summary["illicit"]))
    m3.metric("Xác nhận hợp pháp", format_int(current_summary["licit"]))
    m4.metric("Chưa rõ", format_int(current_summary["unknown"]))

    st.markdown(
        f"Ngoài danh sách mở của bước {step} còn "
        f"**{format_int(current_summary['missed_illicit'])}** giao dịch bất hợp pháp đã biết "
        f"(trên tổng **{format_int(current_summary['illicit_total'])}**)."
    )

    if current_summary["below_budget"]:
        if current_summary["reviewed"] == 0:
            st.info(
                f"Bước {step} không có giao dịch nào vượt ngưỡng mô hình nên mở 0 giao dịch "
                f"(ngân sách đang chọn là {format_int(k)})."
            )
        else:
            st.info(
                f"Hàng đợi chỉ gồm giao dịch vượt ngưỡng mô hình: bước {step} chỉ có "
                f"{format_int(current_summary['total_alerts'])} cảnh báo, ít hơn ngân sách "
                f"{format_int(k)}, nên chỉ mở {format_int(current_summary['reviewed'])} giao dịch."
            )

    st.plotly_chart(
        build_queue_stacked_figure(step_summaries, k=k, drift_step=drift_step),
        width="stretch",
    )
    st.caption(
        'Mục "Chưa rõ" không có nghĩa là cảnh báo sai, vì dữ liệu gốc không gán nhãn cho phần lớn giao dịch.'
    )

    st.subheader(f"Danh sách giao dịch được mở tại bước {step}")
    if not current_summary["items"]:
        st.caption(f"Không có giao dịch nào được mở tại bước {step}.")
    else:
        queue_df = pd.DataFrame(
            [
                {
                    "Thứ hạng": item["rank"],
                    "Mã giao dịch": item["tx_id"],
                    "Điểm rủi ro": round(float(item["score"]), 4),
                    "Kết quả": QUEUE_LABEL_VI.get(item["label"], item["label"]),
                }
                for item in current_summary["items"]
            ]
        )
        st.dataframe(queue_df, width="stretch", hide_index=True)


def _render_evaluation_page(api: Any) -> None:
    st.header("Đánh giá mô hình")

    models_data = api.models()
    eval_data = api.evaluation()
    selected = models_data.get("selected") or {}
    selected_run = selected.get("run")

    if selected_run:
        threshold = selected.get("threshold")
        thresh_txt = f"{float(threshold):.4f}" if threshold is not None else "không rõ"
        st.info(
            f"Mô hình đang phục vụ: **{format_run_label(str(selected_run))}** "
            f"(seed {selected.get('seed', '?')}, ngưỡng cảnh báo {thresh_txt})."
        )

    show_auxiliary = st.checkbox(
        "Hiện cả thí nghiệm phụ và đối chứng",
        value=False,
        key="show_auxiliary_runs",
    )
    st.plotly_chart(
        build_evaluation_ap_figure(
            eval_data,
            selected_run=selected_run,
            include_auxiliary=show_auxiliary,
        ),
        width="stretch",
    )

    st.subheader("So sánh theo cặp kèm khoảng tin cậy 95%")
    ctrl_metric, ctrl_period = st.columns(2)
    with ctrl_metric:
        metric_choice = st.radio(
            "Chỉ số so sánh",
            options=["average_precision", "f1"],
            format_func=lambda key: METRIC_LABELS.get(key, key),
            horizontal=True,
            key="comparison_metric",
        )
    with ctrl_period:
        period_choice = st.radio(
            "Giai đoạn",
            options=["all", "before_43", "from_43"],
            format_func=lambda key: PERIOD_LABELS.get(key, key),
            horizontal=True,
            key="comparison_period",
        )

    st.plotly_chart(
        build_comparisons_figure(
            eval_data.get("comparisons") or [],
            metric=metric_choice,
            period=period_choice,
        ),
        width="stretch",
    )
    st.caption(
        "Cách đọc: Chấm nằm bên phải đường mốc 0 nghĩa là mô hình A cao hơn mô hình B. "
        "Chấm đặc biểu thị khoảng tin cậy 95% không chứa 0 (khác biệt rõ rệt); "
        "chấm rỗng biểu thị khoảng tin cậy chứa 0 (chưa đủ bằng chứng khác biệt). "
        "Di chuột vào từng điểm để xem mã A, B, hiệu số và khoảng tin cậy."
    )


def _render_drift_page(api: Any) -> None:
    st.header("Theo dõi dịch chuyển dữ liệu (Drift)")

    drift_data = _get_drift_data(api)
    summary = summarize_drift(drift_data)
    drift_step = summary["drift_step"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"AP trung bình (trước bước {drift_step})", _fmt_metric(summary["ap_before"]))
    c2.metric(f"AP trung bình (từ bước {drift_step})", _fmt_metric(summary["ap_from"]))
    c3.metric(
        f"PSI đặc trưng cục bộ (trước {drift_step})",
        _fmt_metric(summary["psi_local_before"]),
        help="PSI trung bình của nhóm đặc trưng cục bộ mà mô hình đang dùng.",
    )
    c4.metric(
        f"PSI đặc trưng cục bộ (từ {drift_step})",
        _fmt_metric(summary["psi_local_from"]),
        help="PSI trung bình của nhóm đặc trưng cục bộ mà mô hình đang dùng.",
    )

    if summary["psi_insufficient"]:
        st.warning(
            f"Từ bước {drift_step} trở đi, AP trung bình giảm hơn một nửa "
            f"({_fmt_metric(summary['ap_before'])} xuống {_fmt_metric(summary['ap_from'])}) "
            f"trong khi PSI đặc trưng cục bộ (nhóm mà mô hình đang dùng) thay đổi dưới 10% "
            f"({_fmt_metric(summary['psi_local_before'])} so với {_fmt_metric(summary['psi_local_from'])}). "
            "Theo dõi phân phối đầu vào là chưa đủ: cần đối chiếu cảnh báo với kết quả điều tra "
            "và đánh giá lại mô hình khi có nhãn mới."
        )

    st.plotly_chart(build_drift_metrics_figure(drift_data), width="stretch")
    st.plotly_chart(build_drift_illicit_figure(drift_data), width="stretch")
    st.plotly_chart(build_drift_psi_figure(drift_data), width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="FinGuard — Giám sát chống rửa tiền",
        layout="wide",
    )

    # Streamlit drops the state of widgets that are not rendered, so keep shared controls across pages.
    st.session_state["time_step"] = st.session_state.get("time_step", MIN_STEP)
    st.session_state["queue_k"] = st.session_state.get("queue_k", DEFAULT_QUEUE_K)
    st.session_state["casework_day"] = st.session_state.get(
        "casework_day", DEFAULT_CASEWORK_DAY
    )
    st.session_state["casework_k"] = st.session_state.get("casework_k", DEFAULT_QUEUE_K)
    st.session_state["casework_per_account"] = st.session_state.get(
        "casework_per_account", False
    )

    api = _get_client()
    api_url = getattr(
        api,
        "base_url",
        os.environ.get("FINGUARD_API_URL", DEFAULT_API_URL),
    )

    try:
        health = api.health()
    except ApiUnavailableError as exc:
        _render_api_unavailable(api_url, str(exc))
        return
    except ApiHttpError as exc:
        st.error(f"API trả về lỗi HTTP {exc.status_code}: {exc.detail}")
        return
    except ApiError as exc:
        st.error(
            f"Phản hồi từ FinGuard API tại `{api_url}` không đúng định dạng: {exc} "
            "Vui lòng kiểm tra cổng đang dùng hoặc biến môi trường `FINGUARD_API_URL`."
        )
        return

    st.sidebar.title("FinGuard AML")
    model_id = health.get("model")
    model_txt = format_run_label(str(model_id)) if model_id else "không rõ"
    st.sidebar.caption(f"Mô hình đang chạy: **{model_txt}**")
    page = st.sidebar.radio(
        "Trang",
        options=[
            "Phát lại",
            "Hàng đợi điều tra",
            "Điều tra giao dịch mới",
            "Đánh giá",
            "Drift",
        ],
        key="page",
    )
    if page == "Điều tra giao dịch mới":
        st.sidebar.caption(
            "Điều tra giao dịch mới qua API /v2 (không hiển thị nhãn thật)."
        )
    else:
        st.sidebar.caption(
            "Chế độ phát lại dữ liệu lịch sử Elliptic Bitcoin (time step 35–49)."
        )

    try:
        if page == "Phát lại":
            _render_replay_page(api)
        elif page == "Hàng đợi điều tra":
            _render_queue_page(api)
        elif page == "Điều tra giao dịch mới":
            render_casework_page(api)
        elif page == "Đánh giá":
            _render_evaluation_page(api)
        else:
            _render_drift_page(api)
    except ApiUnavailableError as exc:
        _render_api_unavailable(api_url, str(exc))
    except ApiHttpError as exc:
        st.warning(f"API trả về lỗi HTTP {exc.status_code}: {exc.detail}")
    except ApiError as exc:
        st.error(
            f"Phản hồi từ FinGuard API tại `{api_url}` không đúng định dạng: {exc} "
            "Vui lòng kiểm tra cổng đang dùng hoặc biến môi trường `FINGUARD_API_URL`."
        )


if __name__ == "__main__":
    main()

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st

from charts import (
    DEFAULT_QUEUE_K,
    QUEUE_BUDGETS,
    build_related_flow_figure,
    format_int,
)
from client import ApiError, ApiHttpError

DEFAULT_CASEWORK_DAY = 10  # The day scripts/build_live.py prepares
MAX_RECENCY_MINUTES = 4320

# Mirror IBM column value ordering without importing finguard (separate container).
PAYMENT_FORMATS: tuple[str, ...] = (
    "ACH",
    "Bitcoin",
    "Cash",
    "Cheque",
    "Credit Card",
    "Reinvestment",
    "Wire",
)
CURRENCIES: tuple[str, ...] = (
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
)

DECISION_LABELS: dict[str, str] = {
    "suspicious": "Đáng ngờ",
    "cleared": "Bình thường",
    "needs_more": "Cần xem thêm",
}
UNDECIDED_LABEL = "Chưa xử lý"

_ACTOR_VI = {"src": "Bên gửi", "dst": "Bên nhận"}
_TX_ACTION_VI = {"out": "đã chuyển", "in": "đã nhận"}
_PARTNER_ACTION_VI = {"out": "đã chuyển tiền tới", "in": "đã nhận tiền từ"}

_RE_ACTOR_COUNT = re.compile(r"^(src|dst)_(out|in)_(tx|partners)_(\d+)h$")
_RE_ACTOR_AMOUNT = re.compile(r"^(src_out|dst_in)_amount_(mean|std)_(\d+)h$")
_RE_PAIR_COUNT = re.compile(r"^(pair_tx|pair_back_tx)_(\d+)h$")
_RE_RECENCY = re.compile(r"^minutes_since_(src_out|dst_in|pair)$")
_RE_ONEHOT_CURRENCY = re.compile(r"^(paid_currency|received_currency)_(\d+)$")
_RE_ONEHOT_FORMAT = re.compile(r"^format_(\d+)$")


def _format_minutes(minutes: float) -> str:
    total = max(0, int(round(minutes)))
    if total < 60:
        return f"{format_int(total)} phút"
    hours, rem = divmod(total, 60)
    if rem == 0:
        return f"{format_int(hours)} giờ"
    return f"{format_int(hours)} giờ {format_int(rem)} phút"


def explain_reason(feature: str, value: float) -> str:
    """Turn a model feature name and value into a plain Vietnamese sentence.

    Uses pattern templates over feature names and time windows so all 45 history
    features and 42 transaction features are covered without hand-listing each one.
    """
    val = float(value)

    match = _RE_ACTOR_COUNT.match(feature)
    if match:
        actor, direction, kind, hours = match.groups()
        count_txt = format_int(round(val))
        actor_txt = _ACTOR_VI[actor]
        if kind == "tx":
            action = _TX_ACTION_VI[direction]
            return f"{actor_txt} {action} {count_txt} giao dịch trong {hours} giờ trước đó"
        action = _PARTNER_ACTION_VI[direction]
        return f"{actor_txt} {action} {count_txt} tài khoản khác nhau trong {hours} giờ trước đó"

    match = _RE_ACTOR_AMOUNT.match(feature)
    if match:
        role, stat, hours = match.groups()
        role_txt = "bên gửi đã chuyển" if role == "src_out" else "bên nhận đã nhận"
        if stat == "mean":
            return f"Mức tiền trung bình {role_txt} trong {hours} giờ trước đó là {val:+.2f} độ lệch chuẩn"
        return f"Độ biến động số tiền {role_txt} trong {hours} giờ trước đó là {val:.2f} độ lệch chuẩn"

    match = _RE_PAIR_COUNT.match(feature)
    if match:
        kind, hours = match.groups()
        count_txt = format_int(round(val))
        if kind == "pair_tx":
            return f"Hai tài khoản này đã có {count_txt} giao dịch cùng chiều trong {hours} giờ trước đó"
        return f"Bên nhận đã chuyển ngược lại cho bên gửi {count_txt} giao dịch trong {hours} giờ trước đó"

    match = _RE_RECENCY.match(feature)
    if match:
        target = match.group(1)
        if val >= MAX_RECENCY_MINUTES:
            if target == "src_out":
                return "Bên gửi chưa có giao dịch chuyển đi nào trong 72 giờ trước đó"
            if target == "dst_in":
                return "Bên nhận chưa có giao dịch nhận tiền nào trong 72 giờ trước đó"
            return "Hai tài khoản chưa có giao dịch cùng chiều nào trong 72 giờ trước đó"
        elapsed = _format_minutes(val)
        if target == "src_out":
            return f"Lần gần nhất bên gửi chuyển tiền cách đây {elapsed}"
        if target == "dst_in":
            return f"Lần gần nhất bên nhận nhận tiền cách đây {elapsed}"
        return f"Lần gần nhất hai tài khoản giao dịch cùng chiều cách đây {elapsed}"

    if feature == "amount_z":
        direction = "cao hơn" if val >= 0 else "thấp hơn"
        return f"Số tiền giao dịch {direction} mức trung bình ({val:+.2f} độ lệch chuẩn)"
    if feature == "hour":
        total_min = int(round(val * 1440)) % 1440
        hh, mm = divmod(total_min, 60)
        return f"Thời điểm giao dịch trong ngày lúc {hh:02d}:{mm:02d}"
    if feature == "same_bank":
        if val >= 0.5:
            return "Tài khoản gửi và nhận thuộc cùng một ngân hàng"
        return "Tài khoản gửi và nhận thuộc hai ngân hàng khác nhau"
    if feature == "same_account":
        if val >= 0.5:
            return "Tài khoản gửi và tài khoản nhận là cùng một tài khoản"
        return "Tài khoản gửi và tài khoản nhận là hai tài khoản khác nhau"
    if feature == "same_currency":
        if val >= 0.5:
            return "Tiền thanh toán và tiền nhận dùng cùng một loại tiền tệ"
        return "Tiền thanh toán và tiền nhận dùng hai loại tiền tệ khác nhau"

    match = _RE_ONEHOT_CURRENCY.match(feature)
    if match:
        kind, idx_str = match.groups()
        idx = int(idx_str)
        if 0 <= idx < len(CURRENCIES):
            currency = CURRENCIES[idx]
            prefix = "Tiền thanh toán" if kind == "paid_currency" else "Tiền nhận"
            return f"{prefix} là {currency}" if val >= 0.5 else f"{prefix} không phải {currency}"

    match = _RE_ONEHOT_FORMAT.match(feature)
    if match:
        idx = int(match.group(1))
        if 0 <= idx < len(PAYMENT_FORMATS):
            fmt = PAYMENT_FORMATS[idx]
            return (
                f"Hình thức thanh toán là {fmt}"
                if val >= 0.5
                else f"Hình thức thanh toán không phải {fmt}"
            )

    return f"Đặc trưng {feature} có giá trị {val:.2f}"


def _format_time_short(timestamp: Any) -> str:
    text = str(timestamp or "")
    if "T" in text:
        time_part = text.split("T", 1)[1]
    elif " " in text:
        time_part = text.split(" ", 1)[1]
    else:
        return text
    return time_part[:5]


def _format_amount(amount: Any, currency: Any) -> str:
    try:
        num = float(amount)
    except (TypeError, ValueError):
        return f"{amount} {currency}".strip()
    return f"{num:,.2f} {currency}".strip()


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


def _render_v2_not_enabled() -> None:
    st.info(
        "API hiện chưa bật chế độ điều tra giao dịch mới (`/v2`). "
        "Hãy đặt biến môi trường `FINGUARD_LIVE_DIR` rồi khởi động lại API."
    )
    st.markdown(
        "Thư mục trỏ bởi `FINGUARD_LIVE_DIR` cần có `model.joblib` và `metadata.json`. "
        "Ví dụ trên Windows PowerShell:"
    )
    st.code(
        '$env:FINGUARD_LIVE_DIR = "path/to/live_dir"\n'
        "uvicorn finguard.api.app:app --host 127.0.0.1 --port 8000",
        language="powershell",
    )


def _render_footer() -> None:
    st.divider()
    st.caption("Lưu ý: Điểm rủi ro chỉ là gợi ý thứ tự mở, không phải kết luận.")


def render_casework_page(api: Any) -> None:
    """Render the live IBM transaction investigation and decision recording page."""
    st.header("Điều tra giao dịch mới")

    st.session_state.setdefault("casework_day", DEFAULT_CASEWORK_DAY)
    st.session_state.setdefault("casework_k", DEFAULT_QUEUE_K)
    st.session_state.setdefault("casework_per_account", False)

    ctrl_day, ctrl_k = st.columns([1, 3], vertical_alignment="bottom")
    with ctrl_day:
        day = int(
            st.number_input(
                "Chọn ngày",
                min_value=1,
                step=1,
                key="casework_day",
            )
        )
    with ctrl_k:
        k = int(
            st.radio(
                "Ngân sách mở trong ngày (K)",
                options=list(QUEUE_BUDGETS),
                horizontal=True,
                key="casework_k",
            )
        )

    cap_col, note_col = st.columns([2, 5], vertical_alignment="center")
    with cap_col:
        one_per_account = st.toggle(
            "Mỗi tài khoản một giao dịch mỗi ngày",
            key="casework_per_account",
        )
    with note_col:
        st.caption(
            "Giúp thấy nhiều vụ hơn khi ít lượt xem, nhưng ở 200 và 500 lượt mỗi ngày "
            "trên HI-Small thì mất khoảng 7% và 13% số vụ."
        )

    try:
        queue_data = (
            api.live_queue(day=day, k=k, per_account=1)
            if one_per_account
            else api.live_queue(day=day, k=k)
        )
    except ApiHttpError as exc:
        if exc.status_code == 404:
            _render_v2_not_enabled()
            _render_footer()
            return
        raise

    items = list(queue_data.get("items") or [])
    received = int(queue_data.get("received", len(items)))

    if not items:
        st.info(f"Ngày {day} chưa có giao dịch nào được chấm trong hàng đợi.")
        _render_footer()
        return

    handled = sum(1 for item in items if item.get("decision") is not None)
    total_shown = len(items)
    st.markdown(
        f"**Đã xử lý {format_int(handled)} trong {format_int(total_shown)}** "
        f"(tổng {format_int(received)} giao dịch đã nhận trong ngày {day})."
    )
    st.progress(handled / total_shown)

    table_df = pd.DataFrame(
        [
            {
                "Thứ hạng": int(item["rank"]),
                "Mã": int(item["tx_id"]),
                "Điểm": round(float(item["score"]), 4),
                "Giờ": _format_time_short(item.get("timestamp")),
                "Tài khoản gửi": f"{item['from_bank']}:{item['from_account']}",
                "Tài khoản nhận": f"{item['to_bank']}:{item['to_account']}",
                "Số tiền": _format_amount(
                    item.get("amount_paid"), item.get("payment_currency", "")
                ),
                "Quyết định": DECISION_LABELS.get(
                    str(item.get("decision") or ""), UNDECIDED_LABEL
                ),
            }
            for item in items
        ]
    )

    event = st.dataframe(
        table_df,
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"casework_table_{day}_{k}_{int(one_per_account)}",
    )

    tx_ids = [int(item["tx_id"]) for item in items]
    selected_rows = _selected_row_indices(event)
    if selected_rows:
        row_idx = selected_rows[0]
        if 0 <= row_idx < len(tx_ids):
            marker = (day, k, one_per_account, row_idx)
            if marker != st.session_state.get("_casework_last_table_selection"):
                st.session_state["_casework_last_table_selection"] = marker
                st.session_state["casework_selected_tx_id"] = tx_ids[row_idx]

    if st.session_state.get("casework_selected_tx_id") not in tx_ids:
        st.session_state["casework_selected_tx_id"] = tx_ids[0]

    item_by_id = {int(item["tx_id"]): item for item in items}
    selected_tx_id = int(
        st.selectbox(
            "Chọn giao dịch để xem chi tiết",
            options=tx_ids,
            format_func=lambda tid: (
                f"Hạng #{item_by_id[tid]['rank']} — Mã {tid} "
                f"(điểm {float(item_by_id[tid]['score']):.4f})"
            ),
            key="casework_selected_tx_id",
        )
    )

    detail = api.live_transaction(selected_tx_id)

    st.subheader(f"Chi tiết giao dịch {selected_tx_id}")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Thứ hạng trong ngày", f"#{int(detail['rank'])}")
    m2.metric("Điểm rủi ro", f"{float(detail['score']):.4f}")
    m3.metric(
        "Số tiền thanh toán",
        _format_amount(detail.get("amount_paid"), detail.get("payment_currency", "")),
    )
    m4.metric("Hình thức thanh toán", str(detail.get("payment_format", "")))

    received_at_txt = detail.get("received_at") or "Không rõ"
    model_txt = detail.get("model") or "Không rõ"
    st.markdown(
        f"- **Thời gian:** `{detail.get('timestamp', '')}` (Ngày {int(detail['day'])})\n"
        f"- **Thời điểm nhận (UTC):** `{received_at_txt}`\n"
        f"- **Mô hình chấm:** `{model_txt}`\n"
        f"- **Tài khoản gửi:** `{detail['from_bank']}:{detail['from_account']}`\n"
        f"- **Tài khoản nhận:** `{detail['to_bank']}:{detail['to_account']}`\n"
        f"- **Tiền nhận:** `{detail.get('receiving_currency', '')}`"
    )

    st.subheader("Lý do xếp hạng cao")
    reasons = list(detail.get("reasons") or [])
    if reasons:
        lines = [
            f"- {explain_reason(str(r['feature']), float(r['value']))} "
            f"*(đóng góp {float(r['contribution']):+.3f})*"
            for r in reasons
        ]
        st.markdown("\n".join(lines))
    else:
        st.caption("Mô hình đang chạy không cung cấp đóng góp chi tiết cho từng đặc trưng.")

    st.subheader("Dòng tiền liên quan (72 giờ trước đó)")
    related = list(detail.get("related") or [])
    late_related = [r for r in related if r.get("seen_by_model") is False]
    unknown_order = any(
        "seen_by_model" in r and r.get("seen_by_model") is None for r in related
    )
    if late_related:
        st.warning(
            f"Có {format_int(len(late_related))} giao dịch tới trễ (đến sau lúc chấm): "
            "mô hình chưa thấy các giao dịch này khi tính điểm và lý do ở trên."
        )
    st.plotly_chart(build_related_flow_figure(detail), width="stretch")
    if late_related:
        late_lines = [
            f"- **Tới trễ (mô hình chưa thấy lúc chấm)** — Mã `{r['tx_id']}` "
            f"lúc `{r.get('timestamp', '')}`: `{r['src']}` → `{r['dst']}`"
            for r in late_related
        ]
        st.markdown("\n".join(late_lines))
    if unknown_order:
        st.caption(
            "Một số giao dịch liên quan cũ không ghi thứ tự nhận nên chưa rõ "
            "mô hình đã thấy lúc chấm hay chưa."
        )

    st.subheader("Ghi quyết định")
    note_key = f"casework_note_{selected_tx_id}"
    if st.session_state.get("_casework_clear_note_key") == note_key:
        st.session_state["_casework_clear_note_key"] = None
        st.session_state[note_key] = ""

    flash = st.session_state.pop("_casework_flash", None)
    if flash:
        st.success(flash)

    note = st.text_area(
        "Ghi chú (tối đa 500 ký tự, có thể để trống)",
        max_chars=500,
        key=note_key,
    )

    b1, b2, b3 = st.columns(3)
    clicked_decision: str | None = None
    with b1:
        if st.button("Đáng ngờ", key="casework_btn_suspicious"):
            clicked_decision = "suspicious"
    with b2:
        if st.button("Bình thường", key="casework_btn_cleared"):
            clicked_decision = "cleared"
    with b3:
        if st.button("Cần xem thêm", key="casework_btn_needs_more"):
            clicked_decision = "needs_more"

    if clicked_decision is not None:
        try:
            api.record_decision(selected_tx_id, clicked_decision, note=note)
        except ApiError as exc:
            st.warning(
                f"Không thể lưu quyết định, ghi chú đang gõ vẫn được giữ nguyên: {exc}"
            )
        else:
            st.session_state["_casework_clear_note_key"] = note_key
            st.session_state["_casework_flash"] = (
                f"Đã lưu quyết định \"{DECISION_LABELS[clicked_decision]}\" "
                f"cho giao dịch {selected_tx_id}."
            )
            st.rerun()

    st.subheader("Lịch sử quyết định")
    decisions = list(detail.get("decisions") or [])
    if not decisions:
        st.caption("Chưa có quyết định nào được ghi cho giao dịch này.")
    else:
        history_df = pd.DataFrame(
            [
                {
                    "Thời gian (UTC)": str(rec.get("created_at", "")),
                    "Quyết định": DECISION_LABELS.get(
                        str(rec.get("decision", "")), str(rec.get("decision", ""))
                    ),
                    "Ghi chú": str(rec.get("note", "")),
                }
                for rec in decisions
            ]
        )
        st.dataframe(history_df, width="stretch", hide_index=True)

    _render_footer()

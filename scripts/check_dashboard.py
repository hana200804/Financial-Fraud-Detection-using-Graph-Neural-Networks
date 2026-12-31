"""Run from /app inside the dashboard container."""

from streamlit.testing.v1 import AppTest

from client import FinGuardClient


def check_page(app: AppTest, page: str, heading: str) -> None:
    errors = [item.value for item in app.exception] + [item.value for item in app.error]
    errors.extend(item.value for item in app.warning if item.value.startswith("API trả về lỗi HTTP"))
    if errors:
        raise SystemExit(f"{page}\n" + "\n".join(errors))
    if heading not in [item.value for item in app.header]:
        raise SystemExit(f"{page}: page heading not rendered ({heading})")


def main() -> None:
    app = AppTest.from_file("/app/app.py", default_timeout=60)
    app.session_state["time_step"] = 35
    app.run()
    check_page(app, "Phát lại", "Phát lại giao dịch theo thời gian")
    if app.slider(key="time_step").value != 35:
        raise SystemExit("Phát lại: dashboard did not load time step 35")

    with FinGuardClient() as api:
        expected = api.snapshot(35)["alerts"]
    displayed = next((item.value for item in app.metric if item.label == "Số cảnh báo"), "")
    if "".join(displayed.split()) != str(expected):
        raise SystemExit(f"Phát lại: time step 35 shows {displayed!r} alerts, API returned {expected}")
    print(f"Phát lại: time step 35 shows all {expected} alerts")

    for page, heading in (
        ("Hàng đợi điều tra", "Hàng đợi điều tra"),
        # Without FINGUARD_LIVE_DIR this page explains how to turn it on.
        ("Điều tra giao dịch mới", "Điều tra giao dịch mới"),
        ("Đánh giá", "Đánh giá mô hình"),
        ("Drift", "Theo dõi dịch chuyển dữ liệu (Drift)"),
    ):
        app.sidebar.radio(key="page").set_value(page).run()
        check_page(app, page, heading)
        print(f"{page}: rendered successfully")


if __name__ == "__main__":
    main()

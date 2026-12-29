# Tuần 7 (Gemini): Dashboard phát lại giao dịch

Đọc `docs/tasks/week6/README.md` trước, nhất là bảng **Hợp đồng API**. Codex đang viết API theo bảng đó trên nhánh khác. Dashboard chỉ nói chuyện với API, không đọc file dữ liệu và không import `finguard`.

## File được sửa

`dashboard/{app,client,charts}.py`, `dashboard/Dockerfile`, `dashboard/README.md`, `tests/test_dashboard.py`

## Người dùng và việc họ cần làm

Người dùng là chuyên viên chống rửa tiền. Trong một ca, họ cần: xem time step hiện tại có bao nhiêu cảnh báo, chọn cảnh báo đáng xem nhất, hiểu giao dịch đó nối với ai, và biết lúc nào không nên tin mô hình.

## Việc cần làm

### 1. `client.py`

Lớp gọi API bằng `httpx`, địa chỉ lấy từ `FINGUARD_API_URL`, mặc định `http://localhost:8000`, có timeout. API không chạy thì dashboard hiện hướng dẫn khởi động, không hiện traceback.

### 2. `app.py`, ba trang

**Phát lại**
- Chọn time step 35–49 bằng thanh trượt, có nút phát tự chuyển bước và nút dừng.
- Hàng chỉ số: số giao dịch, số cảnh báo, số cảnh báo đúng, sai, và chưa có nhãn. Nhãn chỉ có vì đây là dữ liệu lịch sử; ghi rõ điều đó.
- Bảng cảnh báo theo điểm giảm dần, chọn được một dòng.
- Khi chọn: điểm, ngưỡng, và mạng lưới quanh giao dịch, 1–3 bước.

**Đánh giá**
- AP trên validation và test của mọi mô hình trên cùng một biểu đồ, làm nổi mô hình được chọn.
- Các cặp so sánh kèm khoảng tin cậy, có đường mốc 0.

**Drift**
- F1 và AP theo time step, đánh dấu bước 43. Số illicit và PSI ở biểu đồ riêng bên dưới, cùng trục x.

### 3. `charts.py`

- Hàm thuần nhận dữ liệu, trả về `plotly.graph_objects.Figure`, để test được mà không cần Streamlit.
- Mạng lưới: bố cục bằng NetworkX với seed cố định. Phân biệt giao dịch đang xem, cảnh báo và giao dịch thường bằng cả hình dạng lẫn màu. Vẽ hướng dòng tiền. Di chuột hiện `tx_id`, điểm, nhãn.
- Màu theo thực thể và nhất quán giữa các trang. Dùng `#2a78d6`, `#eb6834`, `#1baf7a` cho nhóm dữ liệu; đỏ chỉ dành cho illicit và cảnh báo.
- Mỗi biểu đồ một trục y. Chữ tiếng Việt có dấu, rõ đơn vị.
- Giá trị `null` hiện thành khoảng trống, không thành số 0.

### 4. Test

- `charts.py`: số node và cạnh đúng; giao dịch đang xem được đánh dấu; danh sách rỗng không lỗi; `null` không thành 0.
- `app.py`: dùng `streamlit.testing.v1.AppTest` với client giả. Cả ba trang chạy không lỗi; API tắt thì hiện hướng dẫn; đổi time step thì số liệu đổi theo.

### 5. `dashboard/Dockerfile`

`python:3.12-slim`, chỉ cài `streamlit plotly networkx httpx`, chạy bằng user thường, cổng 8501, có `HEALTHCHECK` tới `/_stcore/health`.

## Luật chung

- **Không chạy gì nặng trên máy của người dùng**: không `pytest`, Docker, Streamlit hay notebook. Chỉ sửa file và chạy `py_compile` bằng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`. GitHub Actions chạy test.
- Không cài package, không sửa file ngoài danh sách trên. Code ngắn.

## Khi xong

Commit trên nhánh `week-7-dashboard` với tiêu đề ngắn bằng tiếng Anh, không push. Báo cáo bằng tiếng Việt có dấu: output `py_compile`, bảng đối chiếu yêu cầu với số dòng, và điểm chưa chắc.

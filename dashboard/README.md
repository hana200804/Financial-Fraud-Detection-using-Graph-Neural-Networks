# FinGuard Dashboard

Giao diện Streamlit cho chuyên viên chống rửa tiền (AML), phát lại các giao dịch lịch sử của tập Elliptic Bitcoin (time step 35–49). Dashboard chỉ gọi tới FinGuard API qua HTTP, không đọc trực tiếp file dữ liệu và không import gói `finguard`.

## Các trang

- **Phát lại:** chọn time step 35–49 bằng thanh trượt hoặc nút Phát / Dừng; xem chỉ số cảnh báo (kèm tỷ lệ bắt được trên tổng giao dịch bất hợp pháp và cảnh báo độ tin cậy từ mốc drift trở đi); chọn từng cảnh báo trong bảng để xem điểm, ngưỡng và mạng lưới dòng tiền 1–3 bước.
- **Hàng đợi điều tra:** chọn ngân sách mở mỗi bước (`K` = 20, 50, 100, 200, 500; mặc định 100) dùng chung bước thời gian 35–49 với trang Phát lại; xem bốn ô số (đã mở, xác nhận bất hợp pháp, xác nhận hợp pháp, chưa rõ), số giao dịch bất hợp pháp đã biết còn nằm ngoài danh sách, biểu đồ cột chồng cả 15 bước có mốc drift ở bước 43 và bảng chi tiết các giao dịch được mở. Hàng đợi chỉ gồm giao dịch vượt ngưỡng mô hình nên có bước mở ít hơn `K`.
- **Điều tra giao dịch mới:** dùng API `/v2` (cần đặt `FINGUARD_LIVE_DIR` phía API) để mở hàng đợi theo ngày và ngân sách `K` (20, 50, 100, 200, 500), theo dõi tiến độ xử lý, xem lý do xếp hạng bằng tiếng Việt, sơ đồ dòng tiền liên quan trong 72 giờ trước đó, lịch sử quyết định và ghi quyết định mới (`Đáng ngờ`, `Bình thường`, `Cần xem thêm`) kèm ghi chú. Không hiển thị nhãn thật.
- **Đánh giá:** biểu đồ chấm nằm ngang so sánh Average Precision trên validation và test (có tùy chọn hiện thêm thí nghiệm phụ và đối chứng, luôn làm nổi mô hình đang phục vụ) và biểu đồ so sánh theo cặp lọc theo giai đoạn kèm khoảng tin cậy 95%.
- **Drift:** tổng hợp AP và PSI đặc trưng cục bộ (nhóm mà mô hình đang dùng) trước và từ mốc drift trở đi từ dữ liệu API; theo dõi AP, F1, số giao dịch bất hợp pháp (illicit) và chỉ số PSI theo time step trên cùng trục x.

## Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `FINGUARD_API_URL` | `http://localhost:8000` | Địa chỉ gốc của FinGuard API |
| `STREAMLIT_CLIENT_TOOLBAR_MODE` | `viewer` (trong Docker) | Đặt `viewer` để ẩn nút Deploy và thanh công cụ phát triển |

## Chạy cục bộ

Nếu chỉ cần chạy dashboard, cài các thư viện từ thư mục gốc của dự án:

```powershell
python -m pip install -c constraints.txt streamlit plotly networkx httpx
```

Khởi động FinGuard API trước, sau đó chạy từ thư mục gốc của dự án (thêm `STREAMLIT_CLIENT_TOOLBAR_MODE=viewer` hoặc `--client.toolbarMode=viewer` để ẩn nút Deploy):

```powershell
$env:STREAMLIT_CLIENT_TOOLBAR_MODE = "viewer"
streamlit run dashboard/app.py
```

Hoặc truyền trực tiếp qua cờ dòng lệnh:

```powershell
streamlit run dashboard/app.py --client.toolbarMode=viewer
```

Nếu API chạy ở địa chỉ khác:

```powershell
$env:FINGUARD_API_URL = "http://127.0.0.1:8000"
$env:STREAMLIT_CLIENT_TOOLBAR_MODE = "viewer"
streamlit run dashboard/app.py
```

## Chạy bằng Docker

Build từ thư mục gốc của dự án hoặc dùng `docker compose up --build`:

```bash
docker build -t finguard-dashboard -f dashboard/Dockerfile .
docker run --rm -p 127.0.0.1:8501:8501 -e FINGUARD_API_URL=http://host.docker.internal:8000 finguard-dashboard
```

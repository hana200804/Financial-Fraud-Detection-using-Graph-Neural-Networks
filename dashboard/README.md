# FinGuard Dashboard

Giao diện Streamlit cho chuyên viên chống rửa tiền (AML), phát lại các giao dịch lịch sử của tập Elliptic Bitcoin (time step 35–49). Dashboard chỉ gọi tới FinGuard API qua HTTP, không đọc trực tiếp file dữ liệu và không import gói `finguard`.

## Các trang

- **Phát lại:** chọn time step 35–49 bằng thanh trượt hoặc nút Phát / Dừng; xem chỉ số cảnh báo (đúng, sai, chưa có nhãn — kèm ghi chú đây là dữ liệu lịch sử); chọn từng cảnh báo trong bảng để xem điểm, ngưỡng và mạng lưới dòng tiền 1–3 bước.
- **Đánh giá:** so sánh Average Precision trên validation và test giữa các mô hình (làm nổi mô hình được chọn) và biểu đồ chênh lệch theo cặp kèm khoảng tin cậy 95%.
- **Drift:** theo dõi AP và F1 theo time step với mốc bước 43; số giao dịch bất hợp pháp (illicit) và chỉ số PSI (local / aggregated) ở các biểu đồ riêng bên dưới trên cùng trục x.

## Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `FINGUARD_API_URL` | `http://localhost:8000` | Địa chỉ gốc của FinGuard API |

## Chạy cục bộ

Khởi động FinGuard API trước, sau đó chạy từ thư mục gốc của dự án:

```powershell
streamlit run dashboard/app.py
```

Nếu API chạy ở địa chỉ khác:

```powershell
$env:FINGUARD_API_URL = "http://127.0.0.1:8000"
streamlit run dashboard/app.py
```

## Chạy bằng Docker

Build từ thư mục `dashboard/` (hoặc dùng `docker compose up --build` ở thư mục gốc):

```bash
docker build -t finguard-dashboard ./dashboard
docker run --rm -p 127.0.0.1:8501:8501 -e FINGUARD_API_URL=http://host.docker.internal:8000 finguard-dashboard
```

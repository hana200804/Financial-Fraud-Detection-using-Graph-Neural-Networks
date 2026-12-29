# Tuần 7, vòng 2 — Gemini: sửa dashboard sau khi xem với dữ liệu thật

Vòng 1 đã chạy được. Claude mở dashboard với kết quả thật của tập test (28 mô hình, 13 phép so sánh) và thấy các điểm dưới đây.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\week-7-dashboard`, nhánh `week-7-dashboard`.

**Chỉ sửa:** `dashboard/app.py`, `dashboard/charts.py`, `dashboard/README.md`, `dashboard/Dockerfile`, `tests/test_dashboard.py`. Không đổi API.

## Việc cần làm

### 1. Biểu đồ AP ở trang Đánh giá

- Người xem không hiểu mã `E05`. Thêm bảng tên trong `charts.py`, ví dụ `E05` → `XGBoost · local`. Nhãn hiện `XGBoost · local (E05)`. Mã lạ thì hiện nguyên mã.

| Mã | Tên |
|---|---|
| E01, E02 | Logistic Regression · local, · all |
| E03, E04 | Random Forest · local, · all |
| E05, E06 | XGBoost · local, · all |
| E07, E08 | MLP · local, · all |
| E09, E12 | GCN · local, · all |
| E10, E13 | GraphSAGE · local, · all |
| E11, E14 | GAT · local, · all |
| E15, E17 | Random Forest + GCN · local, · all |
| E16 | Random Forest + GraphSAGE · local |
| E03H, E04H | Random Forest (bước 21–29) · local, · all |
| đuôi `T` | như mã gốc, thêm `, có time_step` |
| đuôi `/in_sample`, `/holdout` | thêm `, học chung nhãn` hoặc `, tách time step` |

- Đổi thanh dọc thành **biểu đồ chấm nằm ngang**: mỗi mô hình một dòng, hai chấm (validation và test) nối bằng một đường mảnh, có thanh sai số. Sắp theo AP test, cao nhất ở trên.
- Mặc định bỏ nhóm phụ (đuôi `T`) và nhóm đối chứng (`E03H`, `E04H`). Thêm ô chọn "Hiện cả thí nghiệm phụ và đối chứng". Mô hình đang phục vụ luôn được làm nổi, kể cả khi đổi lựa chọn.
- Thanh sai số đang màu đen nên chìm trên nền tối. Dùng màu của chấm.

### 2. Biểu đồ so sánh theo cặp

- Hiện có 39 dòng, mỗi giai đoạn một dòng, cao hơn 2.800 px. Đổi thành **13 dòng cho một giai đoạn**, chọn giai đoạn bằng `st.radio`: Toàn bộ, Trước bước 43, Từ bước 43. Mặc định Toàn bộ.
- Nhãn dòng chỉ ghi tên phép so sánh. Mã `a`, `b`, hiệu số và khoảng tin cậy nằm trong phần di chuột.
- Khoảng tin cậy không chứa 0 thì chấm đặc, chứa 0 thì chấm rỗng. Ghi chú cách đọc ngay dưới biểu đồ.
- Cao khoảng 40 px mỗi dòng. Tiêu đề và chú giải không được đè nhau.

### 3. Trang Drift

- Câu "Khi PSI tăng mạnh…" **sai với dữ liệu**: PSI không tăng ở bước 43. Thay bằng nội dung tính từ dữ liệu API, không viết cứng con số:
  - AP trung bình các bước trước mốc và từ mốc trở đi.
  - PSI trung bình của feature tổng hợp trước mốc và từ mốc trở đi.
  - Khi AP giảm hơn một nửa mà PSI đổi dưới 10%, hiện kết luận: theo dõi phân phối đầu vào là chưa đủ, cần đối chiếu cảnh báo với kết quả điều tra và train lại khi có nhãn mới.

### 4. Trang Phát lại

- Ô "Cảnh báo đúng" hiện dạng `170 / 182`, mẫu số là tổng illicit của bước, lấy từ `labels.illicit` của `/snapshots/{step}`.
- Từ `drift_step` trở đi, hiện `st.warning`: mô hình không còn đáng tin ở giai đoạn này, bước đang xem bắt được bao nhiêu trên bao nhiêu giao dịch bất hợp pháp. `drift_step` lấy từ API, chỉ gọi một lần mỗi phiên.
- Mũi tên trong mạng lưới gần như không thấy trên nền tối. Tăng kích thước và độ tương phản.

### 5. Chung

- Số đếm dùng khoảng trắng hẹp làm dấu phân cách hàng nghìn (`5 507`), vì `5,507` dễ bị đọc nhầm thành số thập phân trong tiếng Việt.
- Ẩn nút Deploy của Streamlit: biến môi trường `STREAMLIT_CLIENT_TOOLBAR_MODE=viewer` trong `Dockerfile`, và ghi cách làm khi chạy trực tiếp trong `README.md`.

## Kiểm tra

- Cập nhật test cho mọi thay đổi trên. Test phải có: mã lạ không lỗi; nhóm phụ ẩn theo mặc định; đúng 13 dòng với dữ liệu 13 phép so sánh × 3 giai đoạn; chấm rỗng khi khoảng tin cậy chứa 0; cảnh báo ở trang Phát lại có từ bước 43 và không có ở bước 42; câu kết luận về PSI chỉ hiện khi đúng điều kiện.
- **Được chạy** đúng một lệnh test, vì nó nhẹ và máy đã cài Streamlit:

```powershell
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_dashboard.py -q
```

- Không chạy test khác, Docker hay notebook. Không cài package. Cổng 8000 và 8501 đang được Claude dùng, đừng tắt.

## Khi xong

Commit trên nhánh `week-7-dashboard` với tiêu đề ngắn bằng tiếng Anh, không push. Báo cáo bằng tiếng Việt có dấu: output `pytest`, bảng đối chiếu từng yêu cầu với số dòng, và điểm chưa chắc.

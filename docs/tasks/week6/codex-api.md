# Tuần 6 (Codex): API, đóng gói và benchmark

Đọc `docs/tasks/week6/README.md` trước. Bảng hợp đồng API ở đó là chuẩn; Gemini đang viết dashboard theo cùng bảng này, nên không đổi tên trường.

**Dùng skill:** `ponytail` (code ngắn), `tdd-workflow` (viết test trước, không chạy trên máy này), và skill về FastAPI hoặc bảo mật API nếu bạn có.

## File được sửa

`src/finguard/api/{__init__,app,store}.py`, `scripts/{build_serving,benchmark_api}.py`, `tests/{test_api,test_build_serving}.py`, `Dockerfile`, `.dockerignore`, `compose.yaml`

## Việc cần làm

### 1. `store.py`: đọc dữ liệu một lần, tra cứu nhanh

- Nạp `data/serving/` khi khởi động. Thiếu file thì dừng ngay với thông báo nêu tên file và lệnh cần chạy.
- Tra `tx_id` bằng index, không quét cả bảng ở mỗi request. Danh sách kề của đồ thị tạo sẵn.
- Subgraph: duyệt theo chiều rộng, coi cạnh là hai chiều, dừng ở `limit` node và đặt `truncated`. Trả về mọi cạnh có cả hai đầu trong tập node đã chọn, giữ hướng gốc.

### 2. `app.py`

- `create_app(serving_dir: Path) -> FastAPI`, và một `app` cho uvicorn đọc biến môi trường `FINGUARD_SERVING_DIR`, mặc định `data/serving`. Import module không được đọc dữ liệu.
- Dùng `response_model` của Pydantic cho mọi endpoint, để tài liệu `/docs` đầy đủ.
- `POST /predict` chấm lại bằng mô hình thật:
  - Mô hình dạng bảng: chỉ chấm các dòng được hỏi.
  - Mô hình có GNN: chấm trên toàn bộ đồ thị của time step chứa giao dịch, vì điểm phụ thuộc hàng xóm và bậc của hàng xóm.
  - Chỉ import `torch` khi mô hình được chọn cần tới.
- Endpoint gọi mô hình là hàm `def` thường, để FastAPI chạy trong thread pool và không chặn các request khác.

### 3. `build_serving.py`

- Khóa giống `predict_test.py`: cần `--unlock-test` và `selected` khác `null`, kiểm tra trước khi đọc file.
- Chấm mọi giao dịch time step 35–49 bằng mô hình được chọn, seed 42. Dùng lại hàm có sẵn trong `scripts/predict_test.py` và `scripts/evaluate.py`.
- Đối chiếu với `test_scores.parquet` trên giao dịch có nhãn; lệch quá 1e-6 thì dừng.
- Ghi vào thư mục tạm rồi mới thay thế, để không bao giờ có `data/serving/` dở dang.

### 4. Docker

- `Dockerfile`: `python:3.12-slim`, cài package với extra `api`, chạy bằng user thường, có `HEALTHCHECK` gọi `/health` bằng Python. Thêm build arg `EXTRAS` (mặc định `api`) để cài thêm `graph` khi mô hình được chọn cần GNN; khi đó cài `torch` bản CPU.
- `compose.yaml`: service `api` cổng 8000 và `dashboard` cổng 8501, chỉ mở trên `127.0.0.1`. Gắn `./data/serving` ở chế độ chỉ đọc cho `api`. `dashboard` dùng `Dockerfile` ở `dashboard/Dockerfile` (Gemini viết) và biến `FINGUARD_API_URL=http://api:8000`, đợi `api` khỏe rồi mới chạy.
- `.dockerignore`: chỉ cho vào những gì image cần.

### 5. `benchmark_api.py`

Gọi API đang chạy, đo `/transactions/{tx_id}/risk` và `/predict` (1 và 100 giao dịch): p50, p95, số request mỗi giây với 1 và 8 kết nối song song. Chọn `tx_id` bằng seed cố định, bỏ các request khởi động. Ghi `reports/api_benchmark.csv`, kèm tên CPU. Có request lỗi thì dừng, không tính vào kết quả.

### 6. Test

- Mọi endpoint: response đúng hợp đồng, 404 và 422 đúng chỗ, giới hạn của tham số.
- `/predict` bằng điểm lưu sẵn, giữ thứ tự đầu vào, cho cả mô hình dạng bảng và GNN nhỏ.
- Subgraph: khoảng cách đúng, `truncated` đúng, không có cạnh trỏ ra ngoài.
- JSON không chứa `NaN`.
- `build_serving.py`: khóa hoạt động; điểm lệch thì dừng và thư mục cũ còn nguyên.

## Khi xong

Commit trên nhánh `week-6-serving` với tiêu đề ngắn bằng tiếng Anh, không push. Báo cáo bằng tiếng Việt có dấu: output `py_compile`, bảng đối chiếu yêu cầu với số dòng, và điểm chưa chắc.

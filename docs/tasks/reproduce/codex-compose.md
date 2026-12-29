# Tái lập — Codex: chạy Docker Compose với dữ liệu thật trên GitHub Actions

**Mục tiêu:** chứng minh trên một máy sạch rằng tải Elliptic, train lại E05, đóng gói và chạy `docker compose up` ra đúng kết quả trong báo cáo. Hiện CI mới chạy Compose với dữ liệu mẫu.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\compose-real-data`, nhánh `compose-real-data`.

**Chỉ tạo hoặc sửa:** `.github/workflows/full-data.yml`, `scripts/check_serving.py`, `scripts/check_dashboard.py`, `tests/test_check_serving.py`, `colab/week6.sh`. Gemini đang làm song song ở nhánh khác, với `colab/reproduce.*` và `scripts/compare_reports.py`. Đừng tạo các file đó.

**Dùng skill:** trước khi làm, xem danh sách skill bạn có và dùng skill phù hợp cho CI, Docker và kiểm thử. Nêu tên skill đã dùng trong báo cáo.

## Đọc trước

`README.md` (phần Cách chạy lại), `compose.yaml`, `Dockerfile`, `dashboard/Dockerfile`, `.github/workflows/tests.yml`, `colab/week6.sh`, `scripts/build_serving.py`, `scripts/predict_test.py`, `dashboard/app.py`, `dashboard/client.py`, `tests/` của dashboard.

## Việc cần làm

### 1. `scripts/check_serving.py`

Chuyển nguyên đoạn Python kiểm tra API trong `colab/week6.sh` thành script, thêm `--url` (mặc định `http://127.0.0.1:8000`). Giữ đủ hai kiểm tra và giữ nguyên dung sai:

1. `/predict` chấm lại mọi giao dịch trong `data/serving/transactions.parquet`, lệch tối đa `1e-6`.
2. Cảnh báo của cả 15 time step cho đúng F1 seed 42 trong `reports/final_test_by_step.csv`.

Sai thì thoát với mã khác 0 và nêu time step hoặc số lượng bị lệch. Sửa `colab/week6.sh` để gọi script này thay cho đoạn cũ.

### 2. `scripts/check_dashboard.py`

Chạy **bên trong** container dashboard bằng `docker compose exec -T dashboard python - < scripts/check_dashboard.py`. Dùng `streamlit.testing.v1.AppTest` mở `app.py` và lần lượt cả ba trang Phát lại, Đánh giá, Drift. Mỗi trang không được có exception hay thông báo lỗi `st.error`. Ở trang Phát lại, bước 35 phải hiện đúng số cảnh báo mà API trả về.

### 3. `.github/workflows/full-data.yml`

Chạy khi bấm tay (`workflow_dispatch`) và khi pull request sửa một trong các file: `compose.yaml`, `Dockerfile`, `dashboard/**`, `src/finguard/api/**`, `scripts/build_serving.py`, `scripts/check_*.py`, chính workflow này. Quyền `contents: read`, `timeout-minutes: 40`, không dùng secret. Các bước:

1. Cài như job `pytest` trong `tests.yml` (torch bản CPU).
2. `python scripts/prepare_data.py`.
3. `python scripts/train_baselines.py --experiments E05`.
4. `python scripts/predict_test.py --unlock-test`. Tập test đã mở từ tuần 5 và lựa chọn đã khóa, nên đây chỉ là chạy lại.
5. So AP và F1 của E05 cả 5 seed trong `reports/final_test_runs.csv` vừa tạo với bản trong git (`git show HEAD:...`). Lệch quá `1e-4` thì dừng. In bảng lệch.
6. `git checkout -- reports`, vì bước 4 ghi đè báo cáo bằng riêng E05.
7. `python scripts/build_serving.py --unlock-test`.
8. `docker compose up -d --build --wait --wait-timeout 180`, lỗi thì in `docker compose logs`.
9. `python scripts/check_serving.py`, rồi `scripts/check_dashboard.py` trong container.
10. Kiểm tra cả hai container không chạy bằng root, và API không ghi được vào `/app/data/serving`.

### 4. `tests/test_check_serving.py`

Dùng lại fixture và cách tạo gói phục vụ mẫu trong `tests/test_api.py`. Hai trường hợp: API đúng thì qua; đổi một điểm trong Parquet thì báo lỗi. Không gọi mạng ngoài.

## Tiêu chí nghiệm thu

1. Workflow `full-data` xanh trên GitHub ở pull request của nhánh này.
2. AP và F1 của E05 lệch dưới `1e-4` ở cả 5 seed.
3. `/predict` khớp mọi giao dịch, F1 khớp cả 15 bước, chạy qua container.
4. Ba trang dashboard mở được với dữ liệu thật.
5. `tests.yml` không đổi và vẫn xanh.

**Không được** nới dung sai hay bỏ bước để workflow xanh. Không khớp thì báo lại số lệch, đó là kết quả cần biết.

## Giới hạn trên máy này

Máy của chủ dự án thiếu RAM. Chỉ được chạy `pytest tests/test_check_serving.py` và `tests/test_api.py` bằng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`, đặt `PYTHONPATH` trỏ vào `src` của nhánh này. Không train, không Docker, không bật server để đó, không cài package.

## Khi xong

Commit trên nhánh `compose-real-data` với tiêu đề ngắn bằng tiếng Anh, không push. Claude sẽ push, mở pull request và gửi lại log nếu workflow lỗi. Báo cáo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, điểm chưa chắc.

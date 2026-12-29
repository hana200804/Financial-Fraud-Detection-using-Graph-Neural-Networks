# Phần A (Codex): Dự đoán trên test và chi phí inference

Đọc `docs/tasks/week5/README.md` trước.

**Dùng skill:** `mle-workflow` (đánh giá offline, không rò rỉ), `ponytail` (code ngắn), `tdd-workflow` (viết test trước, không chạy trên máy này).

## File được sửa

`scripts/predict_test.py`, `scripts/benchmark_inference.py`, `tests/test_predict_test.py`, `tests/test_benchmark.py`

Đây đều là file mới. Tuần 4 còn đang mở trên cùng thư mục, nên **không sửa file nào khác**.

## Việc cần làm

### 1. `predict_test.py`

- Khóa hai lớp như README tuần 5 yêu cầu.
- Đọc mọi mô hình: `models/*.joblib` (cổ điển, gồm cả biến thể `E01T`–`E06T`), `models/*.pt` (neural), `models/hybrid/*.hybrid.joblib`. Tên `run` của hybrid là `<experiment>/<mode>`.
- **Dừng và báo rõ** nếu một `run` thiếu seed nào trong `configs/evaluation.yaml`, thay vì tính trung bình trên ít seed hơn.
- GNN chấm trên đồ thị test, gồm cả node không nhãn, chỉ có cạnh trong các time step 35–49. Bảng kết quả chỉ giữ giao dịch có nhãn.
- Ngưỡng lấy từ file mô hình. Không tính lại ngưỡng, không train gì.
- Ghi bảng dự đoán theo đúng cột trong README, rồi `final_test_*.csv`. `by_step` lấy từ `metrics_by_step`.
- `scripts/evaluate.py` đã có cách đọc và chấm baseline, neural (`_load_and_score`). Import để dùng lại, không chép.

### 2. `benchmark_inference.py`

Trả lời RQ4. **Chỉ dùng validation (30–34)**, nên không cần mở khóa test.

Với mô hình seed 42 của mỗi `run`, chạy trên CPU, đo:

| Cột | Cách đo |
|---|---|
| `snapshot_ms` | trung vị thời gian chấm toàn bộ một time step, gồm dựng đồ thị và tạo embedding nếu có |
| `snapshot_p95_ms` | phân vị 95 |
| `transactions_per_second` | số node của time step chia cho trung vị |
| `model_mb` | kích thước file trên đĩa |

- Dùng time step nhiều node nhất trong validation. Chạy thử 3 lần không tính, rồi đo 30 lần bằng `perf_counter`.
- Đặt `torch.set_num_threads` và `n_jobs` thành cùng một số luồng cho mọi mô hình. Ghi số luồng và tên CPU vào cột `threads`, `cpu`.
- Ghi `reports/inference_cost.csv`.

### 3. Test

- Thiếu `--unlock-test` thì dừng trước khi đọc file; `selected: null` thì dừng; không file nào được tạo.
- Thiếu một seed thì báo lỗi có tên `run` và seed.
- Bảng dự đoán đúng cột, đúng kiểu, chỉ có time step test và giao dịch có nhãn; `run` của hybrid đúng dạng.
- Điểm trong bảng bằng điểm khi gọi thẳng hàm chấm; ngưỡng bằng ngưỡng trong file mô hình.
- Đổi feature của time step train và validation không làm đổi điểm test.
- Benchmark chỉ nhận dòng validation; đủ cột; giá trị dương. Dùng ít lần lặp trong test.

## Bằng chứng khi báo xong

Output `py_compile`, bảng đối chiếu yêu cầu với số dòng, và điểm chưa chắc. Xác nhận không đọc nhãn hay điểm test thật.

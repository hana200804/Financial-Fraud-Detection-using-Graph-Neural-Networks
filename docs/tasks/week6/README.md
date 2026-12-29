# Tuần 6: Dịch vụ dự đoán (FastAPI, Docker, benchmark)

**Mục tiêu:** đưa mô hình được chọn thành một API chạy được bằng một lệnh, có kiểm thử và số đo hiệu năng.

Hệ thống phát lại giao dịch lịch sử (time step 35–49). Feature của Elliptic ẩn danh, nên API chỉ chấm được giao dịch có sẵn trong dataset.

| Phần | Người làm | Đề bài | Nhánh |
|---|---|---|---|
| API, đóng gói, benchmark | Codex | [codex-api.md](codex-api.md) | `week-6-serving` |
| Dashboard (tuần 7, làm song song) | Gemini | [../week7/gemini-dashboard.md](../week7/gemini-dashboard.md) | `week-7-dashboard` |
| `pyproject.toml`, CI, Colab, nghiệm thu | Claude | (file này) | |

Mỗi phần có phiên làm việc, thư mục và nhánh riêng. Người làm commit trên nhánh của mình; Claude push, mở PR, review và merge.

## Dữ liệu phục vụ: `data/serving/`

`scripts/build_serving.py` tạo một lần, sau khi tập test đã mở ở tuần 5. API chỉ đọc thư mục này.

| File | Nội dung |
|---|---|
| `transactions.parquet` | mọi giao dịch time step 35–49, gồm cả unknown: `tx_id`, `time_step`, `label` (-1, 0, 1), `in_degree`, `out_degree`, `score`, `alert`, và các feature mà mô hình cần |
| `edges.parquet` | `src`, `dst` trong time step 35–49 |
| `model.*` | file của mô hình được chọn, seed 42 |
| `metadata.json` | `run`, `seed`, `suite`, `threshold`, `created_at`, `git_commit` |
| `evaluation.json` | bảng tổng hợp validation và test của mọi run, các cặp so sánh |
| `drift.json` | theo time step: số giao dịch, số illicit, AP và F1 của mô hình được chọn, PSI trung bình của nhóm local và aggregated |

## Hợp đồng API

Mọi response là JSON. `label` trả về dạng chữ: `illicit`, `licit`, `unknown`. Lỗi theo dạng mặc định của FastAPI: `{"detail": ...}`.

| Endpoint | Response 200 | Lỗi |
|---|---|---|
| `GET /health` | `{"status": "ok", "model": "E05"}` | |
| `GET /models` | `{"selected": {metadata}, "runs": [{"run", "val_average_precision", "test_average_precision", "test_f1", "selected"}]}` | |
| `GET /transactions/{tx_id}` | `{"tx_id", "time_step", "label", "in_degree", "out_degree"}` | 404 |
| `GET /transactions/{tx_id}/risk` | `{"tx_id", "score", "threshold", "alert", "model"}` | 404 |
| `GET /transactions/{tx_id}/graph?hops=1&limit=100` | `{"center", "nodes": [{"tx_id", "score", "alert", "label", "distance"}], "edges": [{"src", "dst"}], "truncated"}` | 404, 422 |
| `GET /snapshots/{step}` | `{"time_step", "transactions", "edges", "alerts", "labels": {"illicit", "licit", "unknown"}}` | 404 |
| `GET /snapshots/{step}/alerts?limit=50&offset=0` | `{"time_step", "total", "items": [{"tx_id", "score", "label"}]}`, điểm giảm dần, cùng điểm thì `tx_id` tăng dần | 404, 422 |
| `GET /evaluation` | nội dung `evaluation.json` | |
| `GET /drift` | nội dung `drift.json` | |
| `POST /predict` với `{"tx_ids": [..]}` | `{"model", "predictions": [{"tx_id", "score", "alert"}], "latency_ms"}` theo đúng thứ tự đầu vào | 404 nêu các `tx_id` không có, 422 |

Giới hạn: `hops` 1–3, `limit` 1–500, `offset` từ 0, `tx_ids` 1–100 phần tử không trùng.

`evaluation.json`: `{"runs": [{"run", "val": {metric: {"mean", "std"}}, "test": {metric: {"mean", "std"}}}], "comparisons": [các dòng của final_comparisons.csv]}`
`drift.json`: `{"drift_step": 43, "steps": [{"time_step", "transactions", "illicit", "average_precision", "f1", "psi_local", "psi_aggregated"}]}`. Giá trị không xác định là `null`, không phải `NaN`.

## Luật chung

- **Không chạy gì nặng trên máy của người dùng**: không `pytest`, Docker, train hay server. Chỉ sửa file và chạy `py_compile` bằng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`. GitHub Actions chạy test và build image.
- Test dùng dữ liệu giả, tự tạo thư mục `data/serving/` nhỏ trong `tmp_path`.
- Không cài package, không sửa `pyproject.toml`, `configs/`, `.github/`. Cần thêm thư viện thì ghi trong báo cáo.
- Code ngắn, theo phong cách `src/finguard/`.

## Tiêu chí nghiệm thu

- [x] Test pass trên GitHub Actions; image build được và `GET /health` trả 200 từ container.
- [x] `POST /predict` cho điểm bằng điểm lưu sẵn, lệch không quá 1e-6.
- [x] Alert của từng time step khớp với `final_test_by_step.csv` khi tính lại trên giao dịch có nhãn.
- [x] Có số đo p50, p95 và số request mỗi giây, ghi rõ máy đo.
- [x] Container chạy bằng user thường, dữ liệu gắn vào ở chế độ chỉ đọc.

## Kết quả nghiệm thu (30/12/2026)

Đạt cả 5 tiêu chí. `colab/week6.sh` chạy trên Colab với dữ liệu thật; phần container chạy trên GitHub Actions với dữ liệu mẫu.

- `POST /predict` tính lại điểm cho cả 67.504 giao dịch: lệch 0 so với điểm lưu sẵn.
- Cảnh báo lấy từ API cho ra đúng F1 của cả 15 time step trong `final_test_by_step.csv`.
- Container chạy với hệ thống file chỉ đọc và user thường, `GET /health` trả 200.

Độ trễ trên CPU Intel Xeon 2.00GHz của Colab, 800 request mỗi dòng, máy đo và API nằm trên cùng máy:

| Request | Số kết nối | p50 (ms) | p95 (ms) | Request/giây |
|---|---:|---:|---:|---:|
| `GET /transactions/{id}/risk` | 1 | 1,0 | 1,3 | 946 |
| `GET /transactions/{id}/risk` | 8 | 6,1 | 9,5 | 1.240 |
| `POST /predict`, 1 giao dịch | 1 | 6,4 | 10,0 | 139 |
| `POST /predict`, 1 giao dịch | 8 | 50,9 | 74,3 | 150 |
| `POST /predict`, 100 giao dịch | 1 | 8,4 | 12,5 | 107 |
| `POST /predict`, 100 giao dịch | 8 | 61,0 | 88,1 | 126 |

`/predict` không nhanh hơn khi có 8 kết nối, vì mỗi lần chấm đã dùng hết CPU. Gộp 100 giao dịch vào một request gần như không tốn thêm thời gian.

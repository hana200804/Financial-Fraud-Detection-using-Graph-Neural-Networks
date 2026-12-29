# Phần A (Codex): Mô hình baseline và metric

Đọc `docs/tasks/week2/README.md` trước. Chữ ký hàm, định nghĩa metric, định dạng file mô hình và luật tập test ở đó là bắt buộc.

**Dùng skill:**
- `tdd-workflow`: viết test trước, nhất là cho metric và ngưỡng.
- `mle-workflow`: chỉ phần chống rò rỉ, tái lập và đánh giá. Bỏ qua phần triển khai và monitoring.
- `ponytail`: giữ code ngắn.
- `verification-loop`: trước khi báo xong.

Skill nào yêu cầu commit, cài công cụ hoặc thêm file ngoài danh sách thì bỏ qua bước đó.

## File được sửa

`src/finguard/evaluation/metrics.py`, `src/finguard/evaluation/threshold.py`, `src/finguard/models/baselines.py`, `scripts/train_baselines.py`, `tests/test_metrics.py`, `tests/test_baselines.py`

## Thứ tự làm

Gemini cần `metrics.py` để viết `evaluate.py`, và cần file mô hình để chạy notebook. Vì vậy làm đúng thứ tự này.

### 1. `metrics.py` và `threshold.py`

- `compute_metrics` trả về đúng 7 khóa trong bảng định nghĩa, giá trị là `float` của Python.
- Báo `ValueError` khi: độ dài lệch nhau, `score` có NaN hoặc vô cực, nhãn ngoài {0, 1} (đặc biệt là -1), chỉ có một lớp, hoặc `top_k` lớn hơn số mẫu.
- `best_f1_threshold` trả về một giá trị có thật trong `score`, cho F1 cao nhất theo quy tắc `score >= threshold`. Nếu nhiều ngưỡng cùng F1 thì lấy ngưỡng cao nhất (ít cảnh báo hơn). Kiểm tra đầu vào giống trên, trừ `top_k`.
- XGBoost trả điểm kiểu float32. Đổi sang float64 trước khi so sánh, để ngưỡng lưu ra rồi đọc lại vẫn cho cùng dự đoán.

### 2. `baselines.py`

- `build_model`:
  - `logistic_regression`: `make_pipeline(StandardScaler(), LogisticRegression(...))`
  - `random_forest`: `RandomForestClassifier`, không cần scaler
  - `xgboost`: `XGBClassifier`
  - Cả ba nhận `random_state=seed`. Tên lạ thì báo `ValueError`.
- `train`:
  1. Lấy dữ liệu train và validation bằng `labelled` của tuần 1.
  2. Fit trên train. Riêng XGBoost dùng `eval_set` là validation để early stopping.
  3. Tính điểm validation, chọn ngưỡng bằng `best_f1_threshold`.
  4. Trả về `{"model", "columns", "threshold"}`.

### 3. `train_baselines.py`

- Đọc 3 file config, gọi `load_processed`, **loại ngay các dòng có `split == "test"`**.
- Với mỗi thí nghiệm và mỗi seed: `train`, tính `compute_metrics` trên validation, lưu joblib theo quy ước, gọi `log_run`.
- Tham số gửi MLflow: `model`, `features`, `with_time_step`, `n_features`, `seed`, `threshold` và siêu tham số của mô hình. Tag: `experiment`, `split="val"`. Riêng XGBoost thêm metric `best_iteration`.
- Tên experiment trong MLflow: `finguard-baselines`.
- Có tùy chọn `--experiments E01 E04` để chạy một phần; mặc định chạy hết. ID lạ thì báo lỗi.
- In mỗi run một dòng (id, seed, AP, F1), cuối cùng in tổng số run và thời gian chạy.
- Chạy được từ bất kỳ thư mục nào, giống `prepare_data.py`.
- `mlflow_tracker.py` do Gemini viết đầu tiên. Nếu chưa có thì làm phần khác trước, không tự viết thay.

### 4. Test

`test_metrics.py`:
- So với giá trị tính tay trên ví dụ nhỏ, ghi phép tính trong comment.
- `recall_at_fpr`: đúng ở biên FPR bằng đúng `max_fpr`, và trường hợp không điểm nào khác 0 thỏa điều kiện.
- `precision_at_k`: không trùng điểm; trùng điểm đúng ở vị trí cắt; đổi thứ tự dòng không làm đổi kết quả.
- `best_f1_threshold`: so với cách vét cạn mọi ngưỡng trên nhiều bộ dữ liệu ngẫu nhiên có điểm trùng nhau; kiểm tra cả quy tắc chọn ngưỡng cao nhất.
- Từng loại đầu vào sai đều báo lỗi.

`test_baselines.py`, chạy cho cả ba mô hình với tham số nhỏ:
- Cùng seed cho cùng điểm dự đoán và cùng ngưỡng.
- Sửa toàn bộ feature và nhãn của tập test không làm đổi mô hình và ngưỡng.
- Mean của scaler trong Logistic Regression bằng mean của train có nhãn, không phải của toàn bộ dữ liệu.
- Unknown không tham gia fit.
- Lưu rồi đọc lại joblib vẫn cho cùng dự đoán.
- XGBoost thực sự dừng sớm trên validation.

## Lỗi hay gặp

- Fit scaler trên train cộng validation.
- Dùng `model.predict()` (ngưỡng 0,5) thay vì ngưỡng đã chọn.
- Để thứ tự cột lúc dự đoán khác lúc train.
- Đặt `class_weight` hoặc `scale_pos_weight`: tuần này không dùng, vì ngưỡng đã được chọn riêng.
- Chỉ kiểm tra "chạy không lỗi" thay vì kiểm tra giá trị.

## Bằng chứng khi báo xong

- Output của `python -m pytest` cho toàn bộ repo.
- Output đầy đủ của `python scripts/train_baselines.py` (60 run) và số file trong `models/`.
- Kết quả chạy lại `--experiments E04`: AP có trùng lần đầu không.
- `best_iteration` của XGBoost: có run nào chạm trần 1000 cây không.
- Cảnh báo hội tụ của Logistic Regression, nếu có.
- Skill đã dùng, file đã sửa, điều chưa làm hoặc chưa chắc.

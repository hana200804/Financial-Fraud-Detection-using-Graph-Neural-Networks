# Gemini: script huấn luyện lại sau từng bước

**Mục tiêu:** một script chạy đúng giao thức trong [README.md](README.md), một file test, và một workflow để chạy nó trên máy của GitHub.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\rolling`, nhánh `rolling`.

**Chỉ tạo ba file:** `scripts/rolling_retrain.py`, `tests/test_rolling_retrain.py`, `.github/workflows/rolling.yml`. Không sửa file nào có sẵn, không thêm file cấu hình, không thêm thư viện.

## Đọc trước

- [README.md](README.md): giao thức. Có gì không khớp với đề bài này thì hỏi.
- `src/finguard/models/baselines.py` (`train`, `build_model`), `src/finguard/data/preprocessing.py` (`labelled`, `feature_columns`), `src/finguard/data/split.py` (`assign_split`).
- `src/finguard/evaluation/temporal.py` (`metrics_by_step`), `src/finguard/evaluation/uncertainty.py` (`paired_bootstrap`).
- `scripts/predict_test.py` và `scripts/analyze_final.py`: khuôn mẫu cho `--unlock-test`, `main(argv, root)`, cột dự đoán và ba giai đoạn `all`, `before_43`, `from_43`.
- `.github/workflows/full-data.yml`: khuôn mẫu cho workflow.

## Việc 1. `scripts/rolling_retrain.py`

**Dùng lại, không viết lại:** `train`, `build_model`, `labelled`, `assign_split`, `feature_columns`, `metrics_by_step`, `paired_bootstrap`, và `_predict_positive_proba` của `scripts/evaluate.py` (import theo cách `predict_test.py` đang làm).

Cấu hình đọc từ file có sẵn, không gõ số vào code:

- Mô hình: `selected.experiment` trong `configs/final.yaml`, rồi `experiments` và `params` trong `configs/baseline.yaml`.
- Khoảng bước và seed: `configs/evaluation.yaml`. Độ dài validation là 5 vì `val: [30, 34]`.
- Mốc 43 và bootstrap: `drift_step` và `bootstrap` trong `configs/final.yaml`.

**Các bước:**

1. Từ chối chạy nếu thiếu `--unlock-test`, trước khi đọc bất kỳ file nào.
2. Đọc `nodes.parquet`, chỉ giữ giao dịch có nhãn.
3. Với mỗi seed và mỗi bước `t` của tập test:
   - Tách `known = nodes[time_step < t]` ngay từ đầu, và **chỉ đưa `known` vào phần huấn luyện**. Đây là điều chặn rò rỉ, không được bỏ.
   - Gán `split` cho `known` bằng `assign_split` với train và val đã dời, rồi gọi `train()`. Đó là `retrain`.
   - `refit`: `build_model` với cùng tham số, bỏ `early_stopping_rounds`, `n_estimators` bằng `best_iteration + 1`, học trên toàn bộ `known`. Ngưỡng lấy từ `retrain`.
   - Chấm giao dịch của bước `t`.
   - Mô hình `retrain` ở bước test đầu tiên chính là E05 cố định. Dùng nó chấm **mọi** bước test để có lượt `E05`, không huấn luyện thêm.
4. Gộp dự đoán với các cột `run`, `seed`, `tx_id`, `time_step`, `label`, `score`, `threshold`. Ngưỡng thay đổi theo bước. `paired_bootstrap` đã đọc ngưỡng theo từng dòng nên dùng được luôn.
5. So `E05` với các dòng `E05` trong `reports/final_test_by_step.csv`: cùng seed và bước, bốn cột `average_precision`, `f1`, `precision`, `recall`, lệch không quá `1e-4`. Thiếu dòng, có giá trị không hữu hạn hoặc lệch hơn thì báo lỗi rõ ràng và **không ghi file nào**. In ra mức lệch lớn nhất.
6. Ghi ba file vào `reports/`:

| File | Nội dung |
|---|---|
| `rolling_by_step.csv` | Kết quả của `metrics_by_step` thêm `run`, `seed`. Vì ngưỡng đổi theo bước nên tính riêng từng bước. |
| `rolling_runs.csv` | Mỗi dòng là một `run`, `seed`, `period`: `illicit`, `alerts` (số giao dịch bị gắn cờ), `detected` (số illicit bị gắn cờ), `precision`, `recall`, `f1` tính từ tổng số đếm của giai đoạn, và `step_ap` là trung bình đều AP của các bước trong giai đoạn. |
| `rolling_comparisons.csv` | Cùng cột với `final_comparisons.csv`, cho ba cặp `E05/retrain − E05`, `E05/refit − E05`, `E05/refit − E05/retrain` và ba giai đoạn. |

7. In ra log: tiến độ theo từng seed (không in từng bước), bảng trung bình qua seed của `rolling_runs.csv`, và bảng so sánh.

**Kích thước:** khoảng 120–150 dòng. Không tạo lớp, không thêm tham số dòng lệnh ngoài `--unlock-test`. Comment chỉ cho điều code không tự nói được.

Điểm ép về `float64` trước khi so với ngưỡng, như `_predict_positive_proba` đang làm. Precision, recall và F1 bằng 0 khi mẫu số bằng 0, giống `zero_division=0` trong `metrics_by_step`.

## Việc 2. `tests/test_rolling_retrain.py`

Windows trên máy này chặn `xgboost.dll`, nên test thay `build_model` bằng một mô hình giả có `fit`, `predict_proba`, `best_iteration`. Lưu ý `train()` gọi `build_model` trong `finguard.models.baselines`, còn script gọi bản được import vào script. Dữ liệu giả nhỏ, trong `tmp_path`, theo kiểu `tests/test_predict_test.py`.

Cần đúng các test sau:

1. Thiếu `--unlock-test` thì dừng trước khi chạm vào file nào.
2. **Không rò rỉ:** mô hình giả ghi lại những dòng nó được học và validation. Với mọi bước `t`, bước lớn nhất trong đó phải là `t − 1`. `retrain` có train tới `t − 6` và validation từ `t − 5` tới `t − 1`. `refit` học đủ mọi bước tới `t − 1` với số cây bằng `best_iteration + 1`.
3. Ba file có đủ cột và số dòng. Số trong `rolling_runs.csv` khớp phép tính tay trên một trường hợp nhỏ.
4. Kết quả `E05` lệch với file đã công bố thì báo lỗi và không ghi file nào.

Để biết một dòng thuộc bước nào, cho một cột đặc trưng giả mang luôn giá trị của `time_step`.

## Việc 3. `.github/workflows/rolling.yml`

- Tên `rolling`. Chạy khi `workflow_dispatch`, và khi pull request sửa `scripts/rolling_retrain.py` hoặc chính file workflow này.
- `permissions: contents: read`, `timeout-minutes: 60`, Ubuntu, Python 3.12, cài như `full-data.yml`.
- Các bước: `python scripts/prepare_data.py`, rồi `python scripts/rolling_retrain.py --unlock-test`, rồi lưu ba file `reports/rolling_*.csv` bằng `actions/upload-artifact@v4` với `if-no-files-found: error`.

## Kiểm tra

Chỉ chạy đúng lệnh này trên máy:

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_rolling_retrain.py -q -p no:cacheprovider
```

- Đọc `rolling.yml` bằng `yaml.safe_load` không lỗi.
- Không chạy script với dữ liệu thật, không train, không cài package, không tìm cách vượt qua việc Windows chặn `xgboost.dll`. Claude chạy thật trên GitHub sau khi duyệt.

## Khi báo xong

Không commit, không push. `git status --short` chỉ có ba file mới. Báo bằng tiếng Việt có dấu: output `pytest`, số dòng mỗi file, những hàm đã dùng lại, điểm chưa chắc.

# Gemini: bỏ code thừa và sửa lỗi đóng gói (điểm 5, 6, 8, 9)

**Mục tiêu:** chỉ còn một đường mở tập test, đóng gói dữ liệu tự hồi phục sau khi bị ngắt giữa chừng, và repo không còn script cũ dễ mở nhầm.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\audit-cleanup`, nhánh `audit-cleanup`. Codex làm song song phần thư viện, Docker và README ở nhánh `audit-deps`.

**Chỉ sửa:** `scripts/evaluate.py`, `scripts/build_serving.py`, `scripts/benchmark_inference.py`, `tests/test_evaluate.py`, `tests/test_build_serving.py`, `tests/test_benchmark.py` (chỉ khi cần), `docs/tasks/week2/README.md` (một dòng).

**Chỉ xóa:** `colab/week2.sh`, `colab/week2.ipynb`, `colab/week3.sh`, `colab/week3.ipynb`, `colab/week4.sh`, `colab/week4.ipynb`.

Kết quả chấm điểm không được đổi. Không thêm hàm hay lựa chọn mới ngoài những gì ghi dưới đây.

## Việc 1. `evaluate.py` chỉ chấm validation (điểm 5)

**Lỗi:** `evaluate.py --split test --unlock-test` mở tập test mà không kiểm tra `configs/final.yaml` đã chốt mô hình chưa, trong khi `predict_test.py` có kiểm tra. Các file nó tạo ra không được phần nào dùng.

- Xóa hai lựa chọn `--split` và `--unlock-test`, đoạn kiểm tra khóa, và mọi chỗ dùng `args.split`. Script luôn chấm validation, vẫn ghi ra đúng tên file cũ (`baseline_val_*.csv`, `neural_val_*.csv`).
- Giữ nguyên `--suite`, `_load_and_score` và `_predict_positive_proba`, vì script khác đang dùng.
- Test: xóa ba test chỉ để kiểm tra lựa chọn này (`test_test_split_locked_before_reading_anything`, `test_neural_test_split_locked_before_reading_anything`, `test_evaluate_test_split_runs_when_unlocked_on_synthetic_data`). Trường hợp bước không có giao dịch bất hợp pháp đã có test riêng trong `tests/test_temporal.py`. Các test khác bỏ `"--split", "val"` khỏi tham số, giữ nguyên mọi điều kiện kiểm tra.
- Thêm một test: dữ liệu giả có cả dòng test, sau khi chạy thì `*_val_by_step.csv` không có bước nào của tập test. Nếu test có sẵn đã kiểm tra đúng điều này thì chỉ ra dòng đó, không viết thêm.

## Việc 2. Đóng gói tự hồi phục (điểm 6)

**Lỗi:** `publish()` trong `build_serving.py` tạo thư mục `.serving-previous`. Nếu lần trước bị tắt giữa chừng, thư mục này còn lại và mọi lần sau báo `FileExistsError`.

Sửa ở đầu `publish()`, trước khi thay gói mới:

- Còn gói cũ trong thư mục tạm, `data/serving` **đã mất**: đưa gói cũ về chỗ cũ.
- Còn gói cũ trong thư mục tạm, `data/serving` **vẫn có**: lần trước đã thay xong, chỉ chưa kịp dọn. Xóa gói cũ.
- Thư mục tạm rỗng: dùng lại.

Sau đó chạy tiếp như bình thường. Giữ nguyên phần khôi phục khi `rename` hỏng. Viết test trước cho cả ba trường hợp, thấy chúng hỏng với code cũ rồi mới sửa. Trường hợp đầu phải kiểm tra thêm: nếu lần thay mới cũng hỏng thì gói cũ vẫn còn nguyên ở `data/serving`.

## Việc 3. Một hàm lấy tên CPU (điểm 9)

Xóa `_cpu_name` trong `scripts/benchmark_inference.py`, dùng `cpu_name` của `scripts/benchmark_api.py`. Import theo đúng cách file này đang import từ `evaluate` và `predict_test` (hai nhánh `if __package__`). Xóa import thừa sau khi sửa.

## Việc 4. Script Colab cũ (điểm 8)

- Xóa sáu file ghi ở trên. Giữ `week5.*`, `week6.sh`, `ibm.*`, `reproduce.*`.
- `docs/tasks/week2/README.md` có một dòng nhắc `colab/week2.sh`. Thêm vào ngay sau đó một ghi chú ngắn rằng file đã xóa, `colab/reproduce.ipynb` thay thế. Không đổi phần khác, vì đây là ghi chép của tuần 2.
- Kiểm tra lại `git grep -nE "week[234]\.(sh|ipynb)"` không còn chỗ nào khác trỏ tới.

## Kiểm tra

**Được chạy** đúng lệnh này, vì hai file test đều nhẹ:

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_evaluate.py tests/test_build_serving.py -q -p no:cacheprovider
```

- `tests/test_benchmark.py` không chạy được trên máy này vì Windows chặn `xgboost.dll`. Đừng tìm cách vượt qua. Chỉ kiểm tra cú pháp hai script bằng `python -m py_compile`, phần còn lại chạy trên GitHub Actions.
- Không chạy cả bộ test, không train, không tải dữ liệu, không cài package, không đụng tới `data/serving` thật.

## Khi báo xong

Không commit, không push. `git status --short` chỉ có các file ghi ở đầu đề bài. Báo bằng tiếng Việt có dấu: output `pytest` trước và sau khi sửa, bảng đối chiếu từng việc với file và số dòng, tổng số dòng thêm và bớt, điểm chưa chắc.

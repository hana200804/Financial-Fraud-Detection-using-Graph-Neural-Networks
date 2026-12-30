# Gemini: kiểm tra trên Windows và bốn điểm nhỏ còn lại

**Mục tiêu:** cách cài trong README được kiểm tra trên một máy Windows sạch, và dọn nốt các điểm nhỏ mà đợt review đã bỏ qua.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\audit-polish`, nhánh `audit-polish`. Đợt này chỉ có một người làm.

**Chỉ sửa:** `.github/workflows/tests.yml`, `dashboard/client.py`, `tests/test_dashboard.py`, `scripts/evaluate.py`, `src/finguard/api/store.py`, `colab/ibm.sh`, `colab/week5.sh`.

Kết quả chấm điểm không được đổi dù chỉ một chữ số. Không thêm hàm, lựa chọn hay thư viện mới.

## Việc 1. Chạy bộ test trên Windows

README hướng dẫn cài bằng PowerShell trên Windows, nhưng CI chỉ chạy Linux, nên cách cài đó chưa từng được thử trên máy sạch.

Trong `tests.yml`, job `pytest` chạy trên cả `ubuntu-latest` và `windows-latest` bằng `strategy.matrix`:

- `fail-fast: false`, để một bên hỏng vẫn thấy kết quả bên kia.
- Bước cài Torch từ kho CPU chỉ chạy trên Linux (`if: runner.os == 'Linux'`). Trên Windows, README không có bước này: bản Torch trên PyPI cho Windows vốn đã là bản CPU.
- Các bước còn lại dùng chung. Không tách thành hai job, không đổi job `api-image`.

## Việc 2. Hàm không ai dùng

`FinGuardClient.predict` trong `dashboard/client.py` không được dashboard gọi, chỉ có một dòng test gọi. Xóa hàm, dòng test đó và phần trả lời giả cho `/predict` trong cùng test. Không đụng tới `/predict` của API.

## Việc 3. Một cách lấy điểm của lớp bất hợp pháp

Mọi mô hình trong dự án được huấn luyện với nhãn 0 và 1, nên cột thứ hai của `predict_proba` luôn là lớp bất hợp pháp. Tám chỗ trong code đã dùng thẳng `[:, 1]`, còn hai chỗ tự dò lại `classes_`:

- `_predict_positive_proba` trong `scripts/evaluate.py`: rút gọn, dùng cột 1. **Giữ** tên hàm, vì ba script khác đang gọi. **Giữ** bước đổi sang `float64` và dòng comment giải thích, vì nó quyết định việc so điểm với ngưỡng.
- `Scorer.score` trong `src/finguard/api/store.py`: dùng cột 1, giữ `dtype="float64"`.

## Việc 4. Script dừng mà không nói lý do

`colab/ibm.sh` và `colab/week5.sh` dừng im lặng nếu file cấu hình đã chốt bị sửa so với git, vì `git diff --quiet` không in gì. Thêm thông báo ra stderr rồi thoát với mã 1, theo đúng cách `colab/reproduce.sh` đang làm. `ibm.sh` kiểm tra hai file nên thông báo nêu cả hai.

## Kiểm tra

**Được chạy** đúng lệnh này:

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_dashboard.py tests/test_evaluate.py tests/test_api.py tests/test_build_serving.py -q -p no:cacheprovider
```

- Đọc `tests.yml` bằng `yaml.safe_load` không lỗi. `bash -n` hai file `.sh` không lỗi, và hai file vẫn dùng xuống dòng kiểu LF.
- Thử việc 4 trong một repo git tạm ngoài dự án: file bị sửa thì có thông báo và mã thoát 1, file không sửa thì chạy tiếp.
- `git grep -n "classes_" -- src scripts` không còn kết quả.
- Không chạy cả bộ test, không cài package, không tìm cách vượt qua việc Windows chặn `xgboost.dll`.

## Khi báo xong

Không commit, không push. `git status --short` chỉ có bảy file được phép sửa. Báo bằng tiếng Việt có dấu: output `pytest`, bảng đối chiếu từng việc với file và số dòng, số dòng thêm và bớt, điểm chưa chắc.

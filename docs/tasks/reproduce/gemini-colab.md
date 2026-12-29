# Tái lập — Gemini: chạy lại toàn bộ README trên một máy Colab mới

**Mục tiêu:** một notebook Colab chạy đúng các lệnh trong README từ con số 0, rồi so kết quả với CSV đã commit. Người đọc repo bấm Run all là tự kiểm chứng được.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\reproduce-colab`, nhánh `reproduce-colab`.

**Chỉ tạo hoặc sửa:** `colab/reproduce.sh`, `colab/reproduce.ipynb`, `scripts/compare_reports.py`, `tests/test_compare_reports.py`. Codex đang làm song song ở nhánh khác, với `.github/workflows/full-data.yml`, `scripts/check_*.py` và `colab/week6.sh`. Đừng sửa các file đó.

## Đọc trước

`README.md` (phần Cách chạy lại), `colab/week5.sh`, `colab/week5.ipynb`, `configs/final.yaml`, `scripts/analyze_final.py`, `docs/tasks/week5/README.md`, và dòng đầu của mọi CSV trong `reports/`.

## Việc cần làm

### 1. `scripts/compare_reports.py`

So các CSV vừa tạo trong `reports/` với bản trong git (`git show HEAD:reports/<file>`). Chỉ dùng pandas và thư viện chuẩn. Tiêu chí đã chốt trước khi chạy, không đổi sau khi thấy kết quả:

| Nhóm | So cái gì | Không đạt khi |
|---|---|---|
| E03–E06 và bản đuôi `T` | AP từng seed, validation và test | lệch từ `1e-4` trở lên |
| E01, E02 và bản đuôi `T` | AP từng seed, validation và test | lệch từ `5e-3` trở lên |
| Neural, hybrid, ablation | AP trung bình 5 seed, validation và test | không đặt ngưỡng, chỉ in độ lệch, vì GPU có thể khác loại |
| 13 cặp trong `final_comparisons.csv` | dấu của hiệu số, với mọi dòng AP có khoảng tin cậy đã commit không chứa 0 | dấu bị đảo |

E03H và E04H nằm trong nhóm hybrid. In bảng dễ đọc: mô hình, AP đã commit, AP mới, độ lệch. In số dòng đã so trong từng nhóm. Thiếu file, thiếu mô hình, thiếu seed hoặc có NaN ở một bên thì tính là không đạt và nêu tên. Có mục không đạt thì thoát với mã 1 **sau khi** đã in hết.

### 2. `colab/reproduce.sh`

`set -euo pipefail`, chạy theo đúng thứ tự trong README, mỗi bước in tiêu đề `== ...` và số giây đã chạy:

1. Cài `.[dev]`, ghi `pip freeze`, loại GPU và CPU vào `logs/environment.txt`.
2. `prepare_data.py`.
3. `train_baselines.py`, `evaluate.py --suite baseline`, `train_neural.py`, `evaluate.py --suite neural`, `train_hybrid.py`, `run_ablation.py`.
4. Kiểm tra `configs/final.yaml` không khác bản trong git, rồi `predict_test.py --unlock-test` và `analyze_final.py --unlock-test`.
5. `make_figures.py`, `build_serving.py --unlock-test`.
6. `compare_reports.py`, ghi ra cả `logs/compare.txt`.

Dừng rồi chạy lại trên cùng máy thì không train lại phần đã xong: đặt file đánh dấu trong `logs/done/` sau mỗi bước. Dù bước 6 không đạt vẫn phải đóng gói `reproduce.zip` gồm `reports`, `logs`, `docs/figures`, rồi mới thoát với mã lỗi. Không đóng gói `models` hay `data`.

### 3. `colab/reproduce.ipynb`

Theo mẫu `colab/week5.ipynb`, nhưng `BRANCH = "main"` và **không** giữ lại `models/` hay `data/` từ lần trước: máy phải sạch. Bật sẵn GPU T4 trong metadata. Có một ô Markdown nói ngắn gọn notebook làm gì. Ô cuối tải `reproduce.zip`, chạy được cả khi bước so sánh không đạt. Lưu notebook không kèm output.

### 4. `tests/test_compare_reports.py`

Tạo CSV giả nhỏ trong một repo git tạm. Kiểm tra: giống hệt thì đạt; E05 lệch `2e-4` thì không đạt; E01 lệch `2e-3` thì đạt; neural lệch `0,03` thì đạt nhưng có in ra; một cặp có khoảng tin cậy không chứa 0 bị đảo dấu thì không đạt; một cặp có khoảng tin cậy chứa 0 bị đảo dấu thì đạt; thiếu một seed thì không đạt.

## Tiêu chí nghiệm thu

1. Notebook chạy hết trên một máy Colab mới, không cần sửa tay.
2. Script so sánh đủ mọi mô hình trong báo cáo: 28 dòng của `final_test_summary.csv` và 13 cặp.
3. Mọi mục có ngưỡng đều đạt. Không đạt thì báo số lệch, không nới ngưỡng.

## Giới hạn trên máy này

Máy của chủ dự án thiếu RAM. Chỉ được chạy `pytest tests/test_compare_reports.py`, `bash -n colab/reproduce.sh` và `scripts/compare_reports.py` trên CSV có sẵn (phải ra lệch 0), bằng `D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe`. Không train, không notebook, không cài package, không mở trình duyệt. Claude sẽ chạy notebook trên Colab.

## Khi xong

Commit trên nhánh `reproduce-colab` với tiêu đề ngắn bằng tiếng Anh, không push. Báo cáo bằng tiếng Việt có dấu: output của ba lệnh trên và điểm chưa chắc.

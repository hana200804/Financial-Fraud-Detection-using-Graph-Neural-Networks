# Gemini: đo hàng đợi điều tra

**Mục tiêu:** trả lời "mở `K` giao dịch đầu danh sách thì thấy gì", kể cả khi nhiều giao dịch chưa có nhãn, rồi áp dụng cho hai mô hình Elliptic của v1.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-queue`, nhánh `research-queue`.

**Chỉ tạo:** `src/finguard/evaluation/queue.py`, `scripts/queue_elliptic.py`, `tests/test_queue.py`, `.github/workflows/research-queue.yml`. Không sửa file có sẵn, không thêm thư viện.

> **Thay đổi sau khi chạy (31/12/2026): bỏ `E02`, chỉ giữ `E05`.** Khi huấn luyện lại trên máy GitHub, AP từng bước của `E02` lệch tới 0,019 so với số đã công bố, và hai lần chạy lệch hai kiểu. Logistic Regression dừng trước khi hội tụ hẳn nên mỗi loại CPU cho một mô hình hơi khác. Mức `5e-3` bên dưới vốn là của v1 cho AP trên cả tập, dùng cho từng bước là sai. Hàng đợi phải đến từ đúng mô hình đã công bố, nên không nới mức này.

## Đọc trước

- [README.md](README.md): giao thức đã khóa, phần "Xếp hàng". `configs/research.yaml`: mục `queue`.
- `scripts/predict_test.py`, `scripts/rolling_retrain.py`: cách mở test, nạp mô hình, đối chiếu với số đã công bố.
- `src/finguard/evaluation/temporal.py`, `scripts/build_serving.py` (chấm mọi giao dịch, kể cả chưa có nhãn).

## Việc 1. `queue.py`

Hai hàm. Phần huấn luyện IBM của Claude sẽ gọi cả hai, nên không đổi tên hay cột.

```python
def review_rank(period, tx_id, score) -> np.ndarray:
    """Thứ hạng từ 1 trong từng kỳ: điểm giảm dần, hòa điểm thì tx_id nhỏ đứng trước."""

def queue_counts(period, tx_id, label, score, ks, threshold=None, attempt=None) -> pd.DataFrame:
    """Mỗi dòng là một kỳ và một mức K."""
```

- `period` là ngày hoặc bước thời gian. `label` là 1, 0, hoặc −1 khi chưa có nhãn.
- Có `threshold` thì chỉ mở giao dịch có điểm từ ngưỡng trở lên, nên số được mở có thể ít hơn `K`.
- Kỳ có ít hơn `K` giao dịch thì mở hết. Kỳ không có giao dịch nào qua ngưỡng vẫn có dòng, với số được mở bằng 0.

| Cột | Ý nghĩa |
|---|---|
| `period`, `k`, `reviewed` | kỳ, ngân sách, số thật sự được mở |
| `illicit`, `licit`, `unknown` | kết quả của những giao dịch được mở, cộng lại đúng bằng `reviewed` |
| `illicit_total` | mọi giao dịch illicit đã biết trong kỳ, dù có được mở hay không |
| `attempts`, `attempts_total`, `none`, `none_total` | chỉ có khi truyền `attempt`: số vụ khác nhau được chạm tới, số vụ có mặt trong kỳ, và số giao dịch `NONE` được mở, có mặt |

`attempt` là chuỗi: mã vụ, `"NONE"` cho giao dịch rửa tiền không thuộc vụ nào, `""` cho giao dịch hợp pháp. `NONE` không được đếm là một vụ.

Từ chối đầu vào sai: độ dài khác nhau, điểm không hữu hạn, nhãn khác −1, 0, 1, `tx_id` trùng trong một kỳ, `K` không phải số nguyên dương. IBM có tới 1,1 triệu giao dịch mỗi ngày, nên tính theo mảng, không lặp từng dòng.

## Việc 2. `scripts/queue_elliptic.py`

Cần `--unlock-test`, từ chối trước khi đọc file nào.

1. Nạp `E02` và `E05`, 5 seed trong `configs/evaluation.yaml`, bằng hàm có sẵn. Chấm **mọi** giao dịch bước 35–49, kể cả chưa có nhãn.
2. Đối chiếu phần có nhãn với `reports/final_test_by_step.csv`: AP từng bước lệch không quá `1e-4` với `E05` và `5e-3` với `E02` (Logistic Regression dừng theo dung sai nên lệch nhẹ giữa các CPU). Lệch hơn thì dừng, không ghi file.
3. Tính hàng đợi theo ba cách:

| `policy` | Tập ứng viên |
|---|---|
| `rank` | mọi giao dịch |
| `threshold` | mọi giao dịch, chỉ mở khi qua ngưỡng của mô hình |
| `labelled_only` | chỉ giao dịch có nhãn, không áp ngưỡng. Đây là cách v1 tính, giữ để cho thấy khác biệt. |

4. Ghi `reports/queue_elliptic.csv`: `run`, `seed`, `policy`, rồi các cột của `queue_counts` (đổi `period` thành `time_step`). In bảng trung bình qua seed ở `K` chính cho hai giai đoạn, trước và từ `drift_step` trong `configs/final.yaml`.

Không ghi cột "precision". Khi phần lớn chưa có nhãn, chỉ nói được khoảng: thấp nhất là `illicit / reviewed`, cao nhất là `(illicit + unknown) / reviewed`. In khoảng này trong bảng tóm tắt.

**Số để đối chiếu,** đã được tính độc lập từ điểm lưu trên máy. `E05`, seed 42, `K = 100`:

| `policy` | Bước 35–42 (illicit / licit / unknown) | Bước 43–49 |
|---|---|---|
| `rank` và `threshold` | 358 / 0 / 442 | 0 / 11 / 689 |
| `labelled_only`, chỉ số illicit | 606 | 29 |

`E02` với `labelled_only` cho 397 và 64, có thể lệch vài đơn vị trên CPU khác. Script chỉ in ra các số này, Claude đối chiếu khi duyệt. Không gõ chúng vào code.

## Việc 3. `tests/test_queue.py`

1. Ví dụ nhỏ tính tay: hai kỳ, có hòa điểm, có nhãn −1, kiểm tra mọi cột.
2. Đảo thứ tự dòng đầu vào thì kết quả không đổi.
3. `K` lớn hơn số giao dịch của kỳ. Ngưỡng loại hết một kỳ.
4. `illicit + licit + unknown = reviewed` trên dữ liệu ngẫu nhiên, và khớp một cách tính trực tiếp viết trong test.
5. Hai giao dịch cùng vụ đếm một vụ. `NONE` không tính là vụ.
6. Đầu vào sai thì báo lỗi rõ ràng.
7. Script: thiếu `--unlock-test` thì dừng trước khi đọc file, lệch với số đã công bố thì không ghi file. Dùng mô hình giả như `tests/test_predict_test.py`, vì Windows trên máy này chặn `xgboost.dll`.

## Việc 4. Workflow

`research-queue.yml`: chạy khi `workflow_dispatch` và khi pull request sửa `src/finguard/evaluation/queue.py`, `scripts/queue_elliptic.py` hoặc chính nó. Theo khuôn `rolling.yml`: `prepare_data.py`, `train_baselines.py --experiments E02 E05`, `queue_elliptic.py --unlock-test`, rồi lưu `reports/queue_elliptic.csv` làm artifact.

## Kiểm tra

Chỉ chạy lệnh này trên máy:

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_queue.py -q -p no:cacheprovider
```

Không chạy cả bộ test, không train, không cài package. **Không đụng tới `LI-Small` ở bất cứ đâu.**

## Khi báo xong

Không commit, không push. `git status --short` chỉ có bốn file mới. Báo bằng tiếng Việt có dấu: output `pytest`, số dòng mỗi file, hàm đã dùng lại, điểm chưa chắc.

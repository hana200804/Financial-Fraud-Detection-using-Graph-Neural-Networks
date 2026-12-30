# IBM AML — Phần D: đánh giá và recall theo kiểu rửa tiền

Đọc [README.md](README.md) trước. Giao thức, hợp đồng file và quy tắc làm việc ở đó là bắt buộc.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\ibm-evaluate`, nhánh `ibm-evaluate`.

**Đọc code:** `scripts/analyze_final.py`, `src/finguard/evaluation/{metrics,report,temporal,uncertainty}.py`, `configs/ibm.yaml`, `configs/ibm_final.yaml`, `tests/test_analyze_final.py`.

**Chỉ tạo:** `scripts/ibm_evaluate.py`, `tests/test_ibm_evaluate.py`.

## `scripts/ibm_evaluate.py`

Đọc các file `data/predictions/ibm/<split>/<id>.parquet` do `ibm_predict.py` ghi, không nạp mô hình, không cần torch.

- `--split val|test` bắt buộc. Với `test` thì phải có `--unlock-test` **và** `selected` khác null trong `configs/ibm_final.yaml`, nếu không thì dừng trước khi đọc file nào.
- Phải có đủ 8 thí nghiệm trong `configs/ibm.yaml`, mỗi thí nghiệm đủ 5 seed, cùng một tập `tx_id`, mỗi `(seed, tx_id)` một dòng. Thiếu, thừa hoặc trùng thì dừng và nêu rõ. Mỗi lần chỉ giữ một thí nghiệm trong RAM, trừ khi so sánh cặp.

Ghi các file sau, dùng lại `compute_metrics`, `metrics_by_step`, `write_reports`, `paired_bootstrap`:

| File | Nội dung |
|---|---|
| `reports/ibm_<split>_{runs,summary,by_step}.csv` | Như các báo cáo của Elliptic, khóa `run`. `max_fpr` và `top_k` lấy từ `configs/ibm.yaml` |
| `reports/ibm_<split>_patterns.csv` | `run`, `pattern`, `n`, `recall`, `recall_at_k`: trung bình qua seed của tỷ lệ giao dịch thuộc kiểu đó có điểm từ ngưỡng trở lên, và tỷ lệ nằm trong `top_k` giao dịch điểm cao nhất. Gồm cả `NONE`. Nối với `transactions.parquet` theo `tx_id` |
| `reports/ibm_test_comparisons.csv` | Chỉ với `test`: `name`, `a`, `b`, `metric`, `difference`, `low`, `high` cho 6 cặp trong `configs/ibm_final.yaml` |

`recall_at_k` xử lý điểm bằng nhau ở mép `top_k` giống `precision_at_k` trong `compute_metrics`: các giao dịch bằng điểm chia nhau phần chỗ còn lại.

Cuối cùng in bảng tóm tắt, và với `val` thì in thêm thí nghiệm có AP trung bình cao nhất trong I01–I05. Không tự ghi vào `configs/ibm_final.yaml`.

**RAM và thời gian:** test có 863 nghìn giao dịch × 5 seed cho mỗi thí nghiệm, Colab có 12,7 GB RAM. Chỉ đọc cột cần. Bootstrap được phép chạy khoảng 20 phút tổng cộng.

## Test

Dữ liệu giả nhỏ, không torch, dưới 30 giây.

- Từ chối test khi thiếu cờ hoặc `selected` là null, và không file nào bị đọc hay ghi.
- Báo lỗi khi thiếu thí nghiệm, thiếu seed, trùng `(seed, tx_id)`, khác tập `tx_id`.
- Recall theo kiểu và `recall_at_k` khớp tính tay, gồm trường hợp điểm bằng nhau ở mép.
- Hiệu AP trong file so sánh bằng hiệu của hai AP trung bình trong bảng tóm tắt, và dấu là `a − b`.
- Chạy hai lần cho file giống hệt nhau.

Được chạy đúng file test của mình trên máy này:

```powershell
$env:PYTHONPATH='src'; & 'D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe' -m pytest tests/test_ibm_evaluate.py -q
```

Không chạy cả bộ test, không commit, không push.

## Khi báo xong

- Output của lệnh test trên.
- Bảng đối chiếu: mỗi yêu cầu nằm ở file và dòng nào.
- Chỗ nào chưa chắc.

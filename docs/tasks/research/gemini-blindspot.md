# Gemini: chia lượt mở cho mô hình phụ (R3)

**Mục tiêu:** xem dành một phần lượt mở cho mô hình phụ có tìm thêm được giao dịch rửa tiền không thuộc vụ nào (`NONE`), mà không làm mất nhiều vụ.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-blindspot`, nhánh `research-blindspot`.

**Chỉ tạo:** `scripts/research_blindspot.py`, `tests/test_blindspot.py`. **Chỉ sửa:** `colab/research.sh` (thêm chặng `r3`). Không sửa `configs/research.yaml`, không thêm thư viện.

## Đọc trước

- [README.md](README.md): giao thức, đoạn "Thí nghiệm R3" và "File điểm". `configs/research.yaml`: mục `blindspot`.
- `scripts/research_evaluate.py`: cách đọc điểm, ghép vụ, ghi báo cáo. `src/finguard/evaluation/queue.py`: `review_rank`. `src/finguard/evaluation/attempts.py`: `attempt_hits`.
- `scripts/research_train.py`: lượt `none` đã có sẵn. Nó chỉ học `NONE`, bỏ các dòng thuộc vụ ra khỏi tập huấn luyện, nhưng vẫn chấm mọi giao dịch.

## Việc 1. Cách chia

Với ngân sách `K` mỗi ngày và tỷ lệ `s`:

1. `n = max(1, làm tròn(s × K))` lượt cho mô hình phụ, `K − n` lượt cho mô hình chính.
2. Mô hình chính mở `K − n` giao dịch đầu danh sách của nó.
3. Mô hình phụ mở `n` giao dịch đầu danh sách của nó **chưa được mở**.

Kết quả luôn là đúng `min(K, số giao dịch)` giao dịch khác nhau. Ghép theo cùng seed. Tính theo mảng, mỗi ngày có tới 1,1 triệu dòng.

## Việc 2. `scripts/research_blindspot.py`

1. Đọc điểm của `blindspot.primary` và `blindspot.secondary`, kiểm tra cùng dòng, cùng thứ tự với `transactions.parquet`.
2. Tính cho mọi `s`, thêm `s = 0` (chỉ mô hình chính) và `s = 1` (chỉ mô hình phụ, để biết riêng nó làm được gì), mọi `K`, mọi seed.
3. **Chọn `s` trên `select_days`** ở `K` chính: trong các tỷ lệ của `shares` giữ được ít nhất 95% số vụ của `s = 0`, lấy tỷ lệ có số `NONE` trung bình cao nhất, hòa thì lấy tỷ lệ nhỏ hơn. Không tỷ lệ nào giữ được 95% thì lấy tỷ lệ nhỏ nhất.
4. **Kết luận trên `confirm_days`:** so `s` được chọn với `s = 0`. Bootstrap ghép cặp theo từng giao dịch `NONE` có mặt trong các ngày đó, giá trị mỗi giao dịch là tỷ lệ seed mở được nó, số lần và seed theo mục `bootstrap`. Đạt khi đủ ba điều kiện trong giao thức.
5. Ghi vào `reports/`:

| File | Nội dung |
|---|---|
| `research_r3_shares.csv` | mỗi dòng là `share`, `k`, `seed`, `period` (`select`, `confirm`, `all`, và `day_6` đến `day_10`): `attempts`, `attempts_total`, `illicit`, `none`, `none_total` |
| `research_r3_comparisons.csv` | tỷ lệ được chọn so với 0 ở mọi `K`, cho `confirm` và `all`: `period`, `share`, `k`, `none_a`, `none_b`, `difference`, `low`, `high`, `relative`, `attempts_a`, `attempts_b`, `better` |

6. In tỷ lệ được chọn, bảng trung bình ở `K` chính, kết quả từng ngày, và kết quả so sánh.

## Việc 3. `tests/test_blindspot.py`

1. Ví dụ nhỏ tính tay cho cách chia, trong đó hai mô hình cùng chọn một giao dịch.
2. Dữ liệu ngẫu nhiên: luôn mở đúng `min(K, n)` giao dịch khác nhau. `s = 0` trùng với mô hình chính.
3. Đổi nhãn và mã vụ của `confirm_days` thì tỷ lệ được chọn không đổi.
4. Mỗi điều kiện trong ba điều kiện kết luận có một ca làm nó sai.
5. Chạy cả script trên dữ liệu nhỏ, đối chiếu một vài số với cách tính trực tiếp. Điểm sai thứ tự dòng thì báo lỗi.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_blindspot.py -q -p no:cacheprovider
```

`bash -n colab/research.sh` không lỗi. Chặng `r3`: thiếu `minute.parquet` hoặc `none.parquet` thì chạy `research_train.py --views` cho phần thiếu, rồi chạy script. Claude chạy thật trên Colab. **Không đụng tới `LI-Small`.**

## Khi báo xong

Không commit, không push. Báo bằng tiếng Việt có dấu: output `pytest`, số dòng mỗi file, điểm chưa chắc.

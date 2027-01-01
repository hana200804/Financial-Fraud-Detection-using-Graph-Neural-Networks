# Gemini: giải phẫu nhóm `NONE` (N1, N3)

**Mục tiêu:** cho thấy nhóm `NONE` gồm những loại nào, và giao dịch nào trong đó trông y hệt giao dịch hợp pháp.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-anatomy`, nhánh `none-anatomy`.

**Chỉ tạo:** `scripts/none_anatomy.py`, `tests/test_none_anatomy.py`. Không sửa file nào khác, không thêm thư viện.

## Đọc trước

- [README.md](README.md): giao thức, bảng "Loại giao dịch" và **hợp đồng dữ liệu**. Codex đang viết phần tạo ra `extra.parquet` và `lifetime.parquet`. Bạn chỉ cần đọc đúng tên cột đã chốt, nên hai phần làm song song được.
- `scripts/research_new_attempts.py`: kiểu script ngắn mà phần này nên theo. `src/finguard/evaluation/attempts.py`: cách phân biệt vụ và `NONE`.

## Việc 1. Hàm `transaction_kinds`

`transaction_kinds(lifetime, payment_format, big_payer)` trả về `big_payer`, `one_off` hoặc `other` cho từng dòng, xét điều kiện đúng thứ tự trong README. Claude sẽ import hàm này cho phần N2 và N4, nên giữ đúng tên và ba tham số đó. Ngưỡng lấy từ `configs/none.yaml`.

## Việc 2. Các bảng

Ba nhóm: `licit` (nhãn 0), `attempt` (thuộc một vụ), `NONE`. Chỉ tính trên `folds.score_days`, trừ khi ghi khác. Ghi vào `reports/`:

| File | Mỗi dòng | Cột |
|---|---|---|
| `none_kinds.csv` | `kind` × `group` | `rows`, `payers` (số người gửi khác nhau), `share` (phần của `group` rơi vào `kind`), `rate` (phần của `kind` là `group` này) |
| `none_formats.csv` | `payment_format` × `group` | `rows`, `share` |
| `none_twins.csv` | `kind` × `group`, với `group` là `attempt` và `NONE` | `rows`, `with_twin`, `share`, `median_twins`, và `with_earlier_twin` |
| `none_big_payers.csv` | một người gửi loại `big_payer` | `payer`, `owner_kind`, `rows`, `none`, `rate` |
| `none_trail.csv` | một dấu vết × `group` | `trail`, `group`, `rows`, `with_trail`, `share` |

- **Bản sao** của một giao dịch rửa tiền là giao dịch **hợp pháp** có cùng `src`, `dst`, `amount_paid` và `payment_format`, ở bất kỳ ngày nào trong mười ngày. `with_earlier_twin` chỉ đếm bản sao ở phút trước đó. `median_twins` là trung vị số bản sao của những giao dịch có bản sao.
- **Dấu vết** là một giao dịch rửa tiền ở phút trước phút đang xét, tính từ ngày 1, với nhãn được biết đầy đủ. Sáu dấu vết: tài khoản gửi từng nhận tiền bẩn, từng gửi tiền bẩn; chủ bên gửi từng nhận, từng gửi; tài khoản nhận từng nhận, từng gửi.
- **Xổ số:** với các `big_payer` có ít nhất 1.000 giao dịch trong kỳ chấm, kiểm định khi bình phương xem tỷ lệ `NONE` có như nhau giữa các tài khoản không. Giá trị kỳ vọng dùng tỷ lệ chung. In thống kê, bậc tự do và giá trị p. SciPy đã có sẵn trong môi trường.

Cuối script in các bảng, làm tròn cho dễ đọc. Dữ liệu có 5 triệu dòng, và sẽ chạy lại trên bộ khoảng 32 triệu dòng: tính theo mảng, không lặp Python theo dòng. `main(root)` nhận thư mục gốc như các script khác.

## Việc 3. `tests/test_none_anatomy.py`

1. Ví dụ nhỏ tính tay cho `transaction_kinds`, gồm một dòng thỏa cả hai điều kiện (phải ra `big_payer`).
2. Bản sao: cùng mọi thứ nhưng khác hình thức thì không phải bản sao; bản sao cũng mang nhãn rửa tiền thì không tính; bản sao cùng phút thì không tính vào `with_earlier_twin`.
3. Dấu vết: giao dịch rửa tiền ở cùng phút hoặc về sau không được tính.
4. Chạy cả script trên một thư mục nhỏ, đối chiếu vài ô với cách tính thẳng. Tổng `rows` của `none_kinds.csv` bằng số giao dịch trong kỳ chấm.
5. Các file đầu vào lệch dòng nhau thì báo lỗi.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_none_anatomy.py -q -p no:cacheprovider
```

Không chạy dữ liệu thật. Claude chạy trên Colab.

## Khi báo xong

Commit trên nhánh `none-anatomy`, không push. Báo bằng tiếng Việt có dấu: output `pytest`, số dòng mỗi file, điểm chưa chắc.

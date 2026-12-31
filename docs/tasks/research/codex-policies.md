# Codex: cách chia lượt mở (R2)

**Mục tiêu:** với cùng điểm số và cùng số lượt mở, thử các cách chọn giao dịch để chạm tới nhiều vụ khác nhau hơn.

Xếp thẳng theo điểm có thể dồn cả 100 lượt vào vài tài khoản. Mở giao dịch thứ mười của một vụ đã thấy thì không tìm thêm được vụ nào.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-cases`, nhánh `research-cases`.

**Dùng skill:** `mle-workflow`, `tdd-workflow`, `ponytail`, `verification-loop`. Skill nào không có thì bỏ qua. Skill yêu cầu commit thì không làm bước đó.

**Chỉ tạo:** `src/finguard/evaluation/policies.py`, `scripts/research_policies.py`, `tests/test_policies.py`. **Chỉ sửa:** `colab/research.sh` (thêm chặng `r2`). Không thêm thư viện, không sửa `configs/research.yaml`.

## Đọc trước

- [README.md](README.md): giao thức. `configs/research.yaml`: mục `policies`, đã khóa.
- `src/finguard/evaluation/queue.py` (`review_rank`), `src/finguard/evaluation/attempts.py` (`attempt_hits`, `compare_queues`), `scripts/research_evaluate.py` (cách đọc điểm và ghi báo cáo).

## Việc 1. `policies.py`

Mỗi cách nhận giao dịch của **một ngày** với `tx_id`, `src`, `dst`, `score`, ngân sách `K` và mức trần `m`, trả về mặt nạ các giao dịch được mở. Luôn mở đúng `min(K, số giao dịch)`. Hòa điểm thì `tx_id` nhỏ đứng trước, hòa tài khoản thì mã nhỏ đứng trước.

| Tên | Cách chọn |
|---|---|
| `transaction` | Theo điểm từ cao xuống. Đây là đối chứng, không có `m`. |
| `cap` | Đi từ điểm cao xuống. Bỏ qua giao dịch nếu bên gửi hoặc bên nhận đã có `m` giao dịch được mở trong ngày. |
| `cap_memory` | Như `cap`, nhưng đếm cả các giao dịch đã mở trong những ngày trước, tổng cộng `memory_days` ngày kể cả hôm nay. |
| `account_max` | Điểm tài khoản là điểm cao nhất trong các giao dịch gửi hoặc nhận của nó trong ngày. Lần lượt theo tài khoản, mở tối đa `m` giao dịch chưa mở có điểm cao nhất. |
| `account_top3` | Như trên, điểm tài khoản là trung bình ba điểm cao nhất. Thiếu thì coi phần thiếu là 0. |
| `component` | Lấy `component_pool × K` giao dịch điểm cao nhất, nối các giao dịch chung tài khoản thành cụm. Điểm cụm là điểm cao nhất. Lần lượt theo cụm, mở tối đa `m` giao dịch. |

Đi hết danh sách mà chưa đủ `K` thì mở tiếp các giao dịch còn lại theo điểm. Giao dịch tự chuyển (`src == dst`) chỉ tính một lần cho tài khoản đó.

Vì mỗi ngày chỉ mở tối đa 500 giao dịch, vòng lặp Python trên phần đầu danh sách là chấp nhận được. Không lặp qua cả ngày 1 triệu giao dịch.

## Việc 2. `scripts/research_policies.py`

1. Đọc điểm của lượt `policies.score` và `src`, `dst`, `label`, `attempt`. **Nhãn, kiểu vụ và mã vụ không được đưa vào `policies.py`.**
2. Chạy mọi cách với mọi `m` trong `per_group`, mọi `K`, mọi seed. `cap_memory` chạy lần lượt theo ngày và chỉ nhớ những gì chính nó đã mở.
3. **Chọn rồi mới xác nhận:** chọn cấu hình có số vụ trung bình cao nhất ở `K` chính trên `select_days`. Hòa thì lấy `m` nhỏ hơn, rồi theo thứ tự trong bảng trên. Sau đó so cấu hình được chọn với `transaction` trên `confirm_days` bằng `compare_queues`. Kết luận chính của R2 chỉ dựa trên phần xác nhận.
4. Ghi vào `reports/`:

| File | Nội dung |
|---|---|
| `research_r2_policies.csv` | mỗi dòng là `policy`, `m`, `k`, `seed`, `period` (`select`, `confirm`, `all`): `attempts`, `attempts_total`, `illicit`, `none`, `none_total` |
| `research_r2_comparisons.csv` | cấu hình được chọn so với `transaction` ở mọi `K`, cho `confirm` và `all`, cùng cột với `research_r1_comparisons.csv` thêm `period` |

5. In cấu hình được chọn, bảng trung bình ở `K` chính, và kết quả so sánh.

## Việc 3. `tests/test_policies.py`

1. Mỗi cách có một ví dụ nhỏ tính tay, trong đó kết quả khác `transaction`.
2. Mọi cách mở đúng `min(K, n)` giao dịch và không mở trùng, trên dữ liệu ngẫu nhiên.
3. `m` rất lớn thì `cap` giống hệt `transaction`.
4. Đảo thứ tự dòng thì kết quả theo `tx_id` không đổi.
5. `cap_memory` quên đúng sau `memory_days` ngày, và không đọc điểm của ngày sau.
6. Script: phần chọn không đọc kết quả của `confirm_days`. Đổi nhãn và mã vụ của `confirm_days` thì cấu hình được chọn không đổi.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_policies.py -q -p no:cacheprovider
```

`bash -n colab/research.sh` không lỗi. Chặng `r2` cần `data/predictions/research/minute.parquet`; thiếu thì chạy `research_train.py --views minute` trước. Đo thời gian trên dữ liệu ngẫu nhiên 100.000 giao dịch một ngày. Claude chạy thật trên Colab. **Không đụng tới `LI-Small`.**

## Khi báo xong

Không commit, không push. Báo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, thời gian đo được, điểm chưa chắc.

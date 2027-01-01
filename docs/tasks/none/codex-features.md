# Codex: trí nhớ dài và chủ tài khoản (N4)

**Mục tiêu:** cho mô hình hai thứ nó đang thiếu: lịch sử tài khoản từ ngày 1, và chủ của tài khoản.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-features`, nhánh `none-features`.

**Dùng skill:** `mle-workflow`, `tdd-workflow`, `ponytail`, `verification-loop`. Skill nào không có thì bỏ qua.

**Chỉ tạo:** `src/finguard/replay/lifetime.py`, `scripts/none_prepare.py`, `tests/test_lifetime.py`. **Chỉ sửa:** `scripts/research_train.py` (thêm sáu lượt chạy), `src/finguard/ibm/data.py` (cho phép tải thêm tệp tài khoản), `tests/test_research.py` (một bài kiểm tra cho lượt chạy mới). Không thêm thư viện.

## Đọc trước

- [README.md](README.md): giao thức và **hợp đồng dữ liệu**. Tên cột và nghĩa của từng cột đã chốt ở đó.
- `src/finguard/replay/history.py`: cách gói khóa và thời gian vào một số nguyên rồi tìm bằng `searchsorted`. `scripts/replay_prepare.py`: cách đọc dữ liệu, ghi file và đo bộ nhớ. `scripts/research_train.py`: `VIEWS` và `read_block`.

## Việc 1. `lifetime.py`

Hai hàm trả về `DataFrame` float32, cùng thứ tự dòng với đầu vào: `lifetime_features(...)` và `owner_features(...)`. Cột đúng theo hợp đồng.

- Chỉ dùng giao dịch ở phút **nhỏ hơn hẳn** phút của dòng đang tính. Giao dịch cùng phút không thấy nhau.
- Không lặp Python theo dòng hay theo tài khoản. Bộ lớn nhất sẽ có khoảng 32 triệu dòng, nên tránh tạo bản sao không cần thiết.
- Kết quả không phụ thuộc thứ tự dòng đầu vào.
- Khóa số nguyên phải báo lỗi khi vượt int64, như `history.py`.

## Việc 2. `scripts/none_prepare.py`

1. Đọc `configs/ibm.yaml` (`raw_dir`, `dataset`, mặc định HI-Small) và `configs/research.yaml` (`replay`, `folds`).
2. Tải `<dataset>_accounts.csv` bằng chính `download` trong `ibm/data.py`. Cách gọi cũ phải giữ nguyên kết quả. Các cột của tệp: `Bank Name`, `Bank ID`, `Account Number`, `Entity ID`, `Entity Name`. Loại chủ là phần trước ` #` trong `Entity Name`. Một cặp ngân hàng và tài khoản xuất hiện nhiều lần thì lấy dòng đầu. Tài khoản không có chủ, hoặc loại chủ lạ, thì báo lỗi rõ ràng.
3. Đọc giao dịch bằng `load_transactions`, kiểm tra `tx_id` và `time_step` trùng khớp với `transactions.parquet`.
4. Ghi `extra.parquet`, `lifetime.parquet`, `owner.parquet` theo kiểu ghi tạm rồi đổi tên. Giá trị không hữu hạn thì báo lỗi.
5. In số dòng, thời gian từng bước và bộ nhớ cao nhất.

Hàm nhận `root` như `replay_prepare.prepare(root)`, để Claude gọi lại cho HI-Medium trong một thư mục riêng.

## Việc 3. Sáu lượt chạy mới

Thêm vào `VIEWS`: `minute_life`, `minute_owner`, `minute_both`, `none_life`, `none_owner`, `none_both`, theo bảng trong README. Các lượt cũ phải cho đúng kết quả như trước.

## Việc 4. Bài kiểm tra

1. So mọi cột với cách tính thẳng bằng vòng lặp, trên dữ liệu ngẫu nhiên có nhiều giao dịch cùng phút, tự chuyển và số tiền lặp lại. Làm như `tests/test_replay.py`.
2. Đổi, thêm hoặc xóa giao dịch ở cùng phút hoặc về sau thì đặc trưng của dòng đang xét không đổi, kể cả `from_owner_accounts`.
3. Đảo thứ tự dòng thì kết quả theo `tx_id` không đổi.
4. Chạy cả `none_prepare.py` trên một thư mục nhỏ, không dùng mạng.
5. Lượt `none_both` chỉ học giao dịch hợp pháp và `NONE`, có đủ cột của bốn khối, và không có cột nào của `extra.parquet`.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_lifetime.py tests/test_research.py tests/test_replay.py tests/test_ibm_data.py -q -p no:cacheprovider
```

Đo thời gian và bộ nhớ trên 1 triệu dòng ngẫu nhiên, rồi ước lượng cho 32 triệu dòng. Không chạy dữ liệu thật.

## Khi báo xong

Commit trên nhánh `none-features`, không push. Báo bằng tiếng Việt có dấu: skill đã dùng, output `pytest`, thời gian và bộ nhớ đo được, điểm chưa chắc.

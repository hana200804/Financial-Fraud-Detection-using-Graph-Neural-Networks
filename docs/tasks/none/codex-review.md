# Codex: soi lỗi trước khi mở HI-Medium

**Mục tiêu:** HI-Medium chỉ được mở một lần. Tìm những lỗi làm kết quả sai, hoặc làm lượt chạy chết giữa chừng, trước khi việc đó xảy ra.

**Thư mục:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-final`, nhánh `none-final`. **Chỉ đọc.** Không sửa file nào. Cần thử thì viết script trong một thư mục tạm ngoài repo.

**Đọc trước:** [README.md](README.md) (giao thức), `configs/none.yaml`, `configs/research.yaml`.

## Cần soi

1. `scripts/none_evaluate.py`: cách đếm, `none_ap`, cặp seed giữa hai lượt, khoảng tin cậy theo từng loại, khi một loại không có giao dịch `NONE` nào.
2. `scripts/none_ceiling.py`: các hàng của đặc trưng, nhãn và điểm có khớp nhau không. Mức trần có thực sự được phép biết nhiều hơn `past_only` không. Nhãn xáo trộn có giữ nguyên số lượng không. Có khi nào `roc_auc_score` hoặc `StratifiedKFold` báo lỗi không.
3. `scripts/research_blindspot.py`, hàm `split_budget`: với `configs/research.yaml`, kết quả R3 có giữ nguyên như trước khi tách hàm không.
4. `scripts/none_final.py` và `open_once` trong `scripts/research_final.py`: khóa trước khi tải, chạy tiếp sau khi bị ngắt, không chấm lần hai, LI-Small vẫn hoạt động như cũ.
5. **Bộ nhớ.** HI-Medium có khoảng 32 triệu giao dịch, gấp 6 lần HI-Small, và máy Colab có 51 GB RAM cùng GPU T4 16 GB. Đi từ `load_transactions`, `replay_prepare`, `none_prepare`, `research_train` (khối lớn nhất là `minute_both`) tới `none_evaluate` và `none_ceiling`. Ước lượng đỉnh bộ nhớ từng bước, chỉ ra bước nào vượt, và cách sửa nhỏ nhất mà không đổi kết quả.
6. Giả định nào chỉ đúng với HI-Small, ví dụ số ngày, loại chủ tài khoản, loại tiền, tệp mô tả vụ.

## Khi báo xong

Liệt kê từng lỗi theo mức nghiêm trọng. Mỗi lỗi cần: file và dòng, dữ liệu nào gây ra, kết quả sai thế nào, cách sửa nhỏ nhất. Không có ví dụ cụ thể thì không nêu. Kèm bảng ước lượng bộ nhớ.

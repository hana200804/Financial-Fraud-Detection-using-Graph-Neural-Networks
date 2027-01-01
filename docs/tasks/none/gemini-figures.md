# Gemini: hình cho phần `NONE`

**Mục tiêu:** ba hình kể trọn câu chuyện: nhóm `NONE` gồm hai loại, một loại là xổ số, loại kia tìm được nhiều hơn khi có thêm thông tin.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-figures`, nhánh `none-figures`.

**Chỉ tạo:** `scripts/none_figures.py`, `tests/test_none_figures.py`. Không sửa file khác, không thêm thư viện. Hình thật sẽ được vẽ khi có kết quả, lượt này không commit hình hay CSV giả.

**Đọc trước:** [README.md](README.md), `scripts/make_figures.py` và `scripts/research_figures.py` (import lại `style_axis`, `save`, `STYLE` và các màu, đừng chép), `scripts/none_anatomy.py`, `scripts/none_evaluate.py`, `scripts/none_ceiling.py` (tên cột của từng bảng).

## Nguồn

Mỗi bảng có hai bản trong `reports/`: `none_<tên>.csv` là HI-Small, `none_final_<tên>.csv` là HI-Medium. Thiếu bản HI-Small thì báo lỗi nêu tên file. Chưa có bản HI-Medium nào thì chỉ vẽ khung HI-Small và in một dòng nói vậy. Có bản HI-Medium mà thiếu một file thì cũng báo lỗi.

## Ba hình

**1. `none_kinds.png`: nhóm `NONE` gồm những gì.** Mỗi bộ dữ liệu một khung. Ba hàng `big_payer`, `one_off`, `other`. Thanh ngang là phần của nhóm `NONE` rơi vào loại đó (`none_kinds.csv`, `group == "NONE"`, cột `share`). Trong mỗi thanh, phần có bản sao hợp pháp y hệt được tô khác (`none_twins.csv`, cột `share` nhân với độ dài thanh). Ghi số giao dịch và phần trăm cạnh thanh.

**2. `none_lottery.png`: loại `big_payer` là xổ số.** Mỗi chấm là một tài khoản có ít nhất 1.000 giao dịch trong kỳ chấm (`none_big_payers.csv`). Trục ngang là `rows` (thang log), trục dọc là `rate` theo phần trăm. Đường ngang là tỷ lệ chung của các tài khoản này. Vùng mờ quanh đường đó là khoảng 95% nếu mọi tài khoản có cùng tỷ lệ chung (`scipy.stats.binom.interval` theo `rows`). Chấm nằm trong vùng mờ nghĩa là không phân biệt được với may rủi.

**3. `none_found.png`: thêm thông tin thì tìm được bao nhiêu.** Mỗi bộ dữ liệu một khung. Trục ngang là `k`, thang log, chỉ ghi các giá trị `k` có trong bảng. Trục dọc là phần `NONE` tìm được (`none / none_total`), trung bình qua các seed, `period == "all"` (`none_runs.csv`). Bốn đường: `none`, `none_life`, `none_owner`, `none_both`, tên ghi ở cuối đường và không đè nhau. Thêm hai đường mảnh, nét đứt là mức trần của `none` và `none_both` (`none_ceiling.csv`, `model == "ceiling"`, cột `none_at_<k>` chia `none_total`).

| Tên trong bảng | Trên hình |
|---|---|
| `none` | Lịch sử 72 giờ |
| `none_life` | Thêm trí nhớ dài |
| `none_owner` | Thêm chủ tài khoản |
| `none_both` | Thêm cả hai |
| `big_payer` | Tài khoản chi trả lớn |
| `one_off` | Khoản ACH một lần |
| `other` | Còn lại |

Tiêu đề chỉ mô tả, chưa kết luận. Chữ có dấu, không chữ nào đè nhau, nền trắng, đọc được khi thu còn 800 px. Không chỉ dùng màu để phân biệt.

## Kiểm tra

1. CSV giả: có đủ ba hình, khi chỉ có HI-Small và khi có cả hai bộ.
2. Thiếu một file thì báo đúng tên.
3. Hàm tính vùng 95% và phần `NONE` tìm được đúng ở một ví dụ tính tay.

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_none_figures.py -q -p no:cacheprovider
```

Vẽ thử bằng CSV giả vào một thư mục tạm ngoài repo, rồi mở từng hình ra xem. Cả file khoảng 200 dòng trở xuống.

Commit trên nhánh `none-figures`, không push. Báo: output `pytest`, số dòng, mô tả từng hình thử, điểm chưa chắc.

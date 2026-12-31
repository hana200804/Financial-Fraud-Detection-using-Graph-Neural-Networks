# Gemini: trang hàng đợi điều tra trên dashboard

**Mục tiêu:** người xem chọn "mỗi bước mở được bao nhiêu giao dịch" và thấy ngay mở ra được gì, gồm cả phần chưa biết đúng sai.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\research-dashboard`, nhánh `research-dashboard`.

**Chỉ sửa:** `dashboard/app.py`, `dashboard/charts.py`, `tests/test_dashboard.py`, `scripts/check_dashboard.py` (nếu script cần biết trang mới), `dashboard/README.md`. Không sửa API, không thêm thư viện. Dashboard chạy trong container riêng, không import được `finguard`.

## Đọc trước

- [README.md](README.md): phần "Xếp hàng". `reports/queue_elliptic.csv`: số để đối chiếu.
- `dashboard/app.py`: cách chuyển trang, giữ `time_step`, lưu dữ liệu trong `st.session_state`, bắt `ApiError`. `_fetch_all_alerts` đã trả cảnh báo xếp sẵn theo điểm rồi `tx_id`, có cả nhãn.
- `GET /snapshots/{step}` cho tổng số illicit, licit, unknown của bước.

## Việc cần làm

1. **Trang mới "Hàng đợi điều tra"**, đặt ngay sau trang phát lại. Dùng chung bước thời gian đang chọn với các trang khác.
2. **Chọn ngân sách** `K`: 20, 50, 100, 200, 500. Mặc định 100.
3. **Bốn ô số của bước đang chọn:** đã mở, xác nhận bất hợp pháp, xác nhận hợp pháp, chưa rõ. Thêm một dòng: còn bao nhiêu giao dịch bất hợp pháp đã biết nằm ngoài danh sách.
4. **Hình cột chồng cho cả 15 bước** ở mức `K` đang chọn: bất hợp pháp, hợp pháp, chưa rõ. Có vạch ở bước 43 như các hình khác. Người xem phải thấy ngay từ bước 43 gần như toàn bộ là "chưa rõ".
5. **Bảng các giao dịch được mở** của bước đang chọn: thứ hạng, mã, điểm, kết quả.
6. **Một câu giải thích** dưới hình: "chưa rõ" không có nghĩa là cảnh báo sai, vì dữ liệu gốc không gán nhãn cho phần lớn giao dịch.

Phần tính toán đặt trong một hàm thuần `summarize_queue(alerts, k, illicit_total)` ở `charts.py` để test không cần Streamlit. Cảnh báo của mỗi bước chỉ tải một lần trong phiên.

Hàng đợi ở đây chỉ gồm giao dịch vượt ngưỡng của mô hình, tức `policy = threshold` trong CSV, nên có bước mở ít hơn `K`. Ghi rõ điều này khi số được mở nhỏ hơn `K`.

Chữ trên trang: tiếng Việt có dấu, câu ngắn, không dùng "recall" hay "precision". Màu lấy từ bảng màu đang có. Ba phần của cột chồng phân biệt được cả khi không nhìn rõ màu, nên có chú thích và số khi rê chuột.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_dashboard.py -q -p no:cacheprovider
```

Test mới: `summarize_queue` với ví dụ tính tay, `K` lớn hơn số cảnh báo, danh sách rỗng. Trang mới chạy qua `AppTest` như các trang khác, đổi `K` thì số đổi, chuyển trang vẫn giữ bước thời gian, API lỗi thì hiện thông báo dễ hiểu.

Không commit, không push. Báo bằng tiếng Việt có dấu: output `pytest`, bảng file và số dòng đã sửa, điểm chưa chắc.

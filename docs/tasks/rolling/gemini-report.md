# Gemini: hình và phần viết cho thí nghiệm huấn luyện lại

**Mục tiêu:** người đọc README và báo cáo hiểu đúng kết quả: huấn luyện lại có giúp, nhưng chỉ hồi phục sau khoảng năm bước.

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\rolling`, nhánh `rolling`.

**Chỉ sửa:** `scripts/make_figures.py`, `tests/test_make_figures.py`, `docs/report.md`, `README.md`. **Chỉ tạo:** `docs/figures/rolling.png`.

**Đọc trước:** giao thức, cách kết luận và phần "Kết quả" trong [README.md](README.md), rồi ba file `reports/rolling_*.csv`. Mọi con số phải lấy từ các file này.

## Việc 1. Hình `rolling.png`

Thêm `plot_rolling(by_step, output)` vào `make_figures.py`, theo kiểu các hàm `plot_*` đang có (`style_axis`, `save`, bảng màu có sẵn), và thêm `rolling_by_step` vào `SOURCES`.

- Một khung, trục ngang là bước 43–49. Mỗi bước có ba cột: tổng số giao dịch bất hợp pháp (xám), số E05 giữ nguyên bắt được (xanh dương), số `E05/refit` bắt được (cam).
- Số bắt được = `recall` × `illicit`, lấy trung bình qua seed.
- Ghi số trên đầu cột, làm tròn đến hàng đơn vị. Chú thích bằng lời dễ hiểu: "Tổng số", "Giữ nguyên mô hình", "Huấn luyện lại sau mỗi bước".
- Tiêu đề nói thẳng kết luận: hồi phục rõ từ bước 48.
- Chữ không được đè lên nhau. Mở ảnh ra xem trước khi báo xong.

Cập nhật `tests/test_make_figures.py`: dữ liệu giả, danh sách ảnh và tên test đang ghi "six". Các ảnh khác trong `docs/figures/` không được thay đổi: chỉ lưu `rolling.png`.

## Việc 2. `docs/report.md`

1. **Mục 7:** thêm tiểu mục "Huấn luyện lại sau mỗi bước" ở cuối mục, gồm cách làm trong hai câu, một bảng, hình, và cách hiểu.
   - Bảng: ba cách dùng nhãn × hai giai đoạn (trước 43, từ 43), cột F1, số illicit bắt được, số cảnh báo.
   - Ghi hiệu F1 chính và KTC 95%: `E05/refit − E05`, từ bước 43.
   - Nói rõ bước 43–47 hầu như không cải thiện, gần như toàn bộ mức tăng đến từ bước 48 và 49.
   - So `E05/retrain` với `E05/refit`: cùng số nhãn, khác ở chỗ có học các bước mới nhất hay không.
2. **Mục 7, đoạn dẫn Weber et al.:** giữ câu về Random Forest của họ, thêm một câu nối sang tiểu mục mới. Không viết là kết quả này bác bỏ bài báo, vì mô hình và cách đánh giá khác nhau.
3. **Mục 1:** thêm một câu vào phát hiện thứ ba.
4. **Mục 10:** sửa câu "Đánh giá cuốn chiếu và bổ sung nhãn sau biến động sẽ cho biết..." vì việc này đã làm. Thay bằng hạn chế còn lại: nhãn được giả định có ngay, kết luận dựa trên hai bước cuối với 92 giao dịch illicit, và thí nghiệm làm sau khi đã mở test.
5. **Cuối mục 11:** một câu cho biết thí nghiệm này chạy lại bằng workflow `rolling`.

## Việc 3. `README.md`

Chỉ sửa đoạn dưới tiêu đề "Mô hình có thể hỏng đột ngột mà không có báo trước". Thêm hai đến ba câu, không dùng thuật ngữ: huấn luyện lại sau mỗi bước giúp số bắt được từ bước 43 tăng từ khoảng 5 lên khoảng 72 trong 169, nhưng phải đến bước 48 mới thấy, vì mô hình cần đủ ví dụ mới. Không thêm hình, không thêm mục.

## Cách viết

- Tiếng Việt có dấu, câu ngắn, dấu phẩy thập phân, giọng văn như phần xung quanh.
- "Vì mô hình cần đủ ví dụ mới" là cách giải thích hợp lý, chưa được chứng minh. Trong báo cáo phải viết là "có thể vì".
- Không viết "đã khắc phục" hay "giải quyết được". Không đổi con số, bảng hay kết luận nào đã công bố. E05 vẫn là mô hình được chọn.

## Kiểm tra

```powershell
$env:PYTHONPATH = "src"
& "D:\Financial Fraud Detection using Graph Neural Networks\.venv\Scripts\python.exe" -m pytest tests/test_make_figures.py -q -p no:cacheprovider
```

Không chạy cả bộ test, không train, không cài package. Không commit, không push. `git status --short` chỉ có năm file trong phạm vi.

**Báo xong bằng tiếng Việt có dấu:** output `pytest`, bảng đối chiếu từng con số đã viết với file và dòng nguồn, điểm chưa chắc.

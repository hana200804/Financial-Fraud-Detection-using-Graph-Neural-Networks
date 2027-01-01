# Đợt 4 — Báo cáo về nhóm `NONE` (Codex)

**Thư mục làm việc:** `D:\Financial Fraud Detection using Graph Neural Networks\.worktrees\none-report`, nhánh `none-report`.

**Chỉ tạo:** `docs/none.md`. Không sửa README, `docs/research.md` hay code.

**Đọc trước:** `docs/tasks/none/README.md` (giao thức, bảng M1–M7), `docs/research.md` mục R3 và mục 5 (để nối tiếp, không chép lại), `configs/none.yaml`, và mọi file `reports/none_*.csv`.

**Skill nên dùng:** `data-analytics` hoặc tương đương để đọc bảng, `documentation` để viết. Không có thì tự làm theo đề bài.

## Bối cảnh

Báo cáo trước kết luận rằng mọi mô hình của dự án bỏ sót gần hết giao dịch rửa tiền ngoài các vụ được mô tả. Báo cáo này trả lời **vì sao**. Người đọc là người phỏng vấn kỹ thuật và sinh viên năm cuối, chưa biết gì về chống rửa tiền.

Làm hai lượt trong cùng phiên:

- **Lượt 1 (bây giờ):** mọi phần dùng số liệu HI-Small, đã có đủ.
- **Lượt 2 (Claude gửi thêm khi có số):** mục HI-Medium và câu trả lời cuối cùng. Chưa được đoán trước kết quả này.

## Lượt 1

Tối đa 170 dòng. Mở đầu bằng 3–4 câu trả lời thẳng câu hỏi chính, để chỗ `<!-- HI-Medium -->` cho phần sẽ thêm.

1. **Nhóm này là gì.** Khoản tiêu tiền bẩn dưới vỏ bọc bình thường (trả lương, mua hàng). Một ví dụ bằng lời thường. Dẫn bài gốc như trong giao thức.
2. **Ba loại, ba câu trả lời khác nhau (N1, N2).** Bảng: loại, số giao dịch, tỷ lệ bị gắn nhãn, AUC học riêng so với nhãn xáo trộn, số tìm được ở K = 100 và 500. Giải thích "bản sao hợp lệ": cùng người gửi, cùng số tiền, cùng hình thức, nhãn khác nhau. Nói rõ vì sao "xổ số" nghĩa là không mô hình nào dùng các cột này tách được, và nêu cả p = 0,036 của kiểm định chi bình phương.
3. **Mô hình kém hay thiếu thông tin? (N2)** So mô hình trần với mô hình thật cùng seed, trong `none_ceiling.csv`. Mô hình trần được học ngay trên những ngày nó chấm, nên nó trả lời "cột này nói được bao nhiêu", không phải kết quả dùng được.
4. **Dấu vết tiền bẩn (N3).** `none_trail.csv`.
5. **Trí nhớ dài và chủ tài khoản (N4).** Bảng số `NONE` ở mọi K cho bốn mô hình phụ. Đổi ra con số người đọc hình dung được: mở bao nhiêu giao dịch thì gặp một khoản `NONE`.
6. **Có đáng dành lượt mở không? (N5)** Tỷ lệ được chọn là 5%. Nói thẳng lợi ích nhỏ tới đâu dù đạt quy tắc.
7. **Điều không định tìm.** `none_attempts.csv`: trí nhớ dài giúp mô hình chính tìm thêm vụ ở K = 100 trở lên, và không giúp ở K = 20. Ghi rõ câu hỏi này được thêm sau khi đã thấy số.
8. **Kiểm tra trên HI-Medium (N6).** Chỉ đặt tiêu đề và bảng giả thuyết rút gọn, cột kết quả để trống.
9. **Hạn chế.** Ít nhất: dữ liệu mô phỏng; "chủ tài khoản" biết trên mọi ngân hàng; năm ngày chấm; ngưỡng 1.000 khoản do người đặt; "không tách được" chỉ đúng với các cột và loại mô hình đã thử.
10. **Ngân hàng thật rút ra điều gì.** Tối đa 8 dòng, không hứa quá số liệu.

## Quy tắc về số

- Mỗi con số phải lấy từ một file trong `reports/` và có link tới file đó ở cuối đoạn hoặc dưới bảng. Tính thêm (tỷ lệ, hiệu) thì nêu công thức khi báo xong.
- Số trung bình qua năm seed dùng `period == "all"`. Dấu phẩy thập phân, một chữ số lẻ cho số đếm.
- Chỉ dùng từ "tốt hơn" khi cột `better` là `True`, hoặc nói rõ điều kiện nào không đạt.
- Không dùng "chứng minh", "đầu tiên", "chưa ai làm".

## Giọng văn

Tiếng Việt có dấu, câu ngắn, từ thường ngày. Thuật ngữ tiếng Anh thì giải thích ở lần đầu. Không khoa trương, không dùng dấu gạch ngang dài, không emoji. Chưa chèn hình, Claude sẽ thêm hình của Gemini sau.

## Khi báo xong

- Viết một đoạn Python ngắn (không lưu vào repo) để đối chiếu lại các số trong bảng với file CSV, báo đã đối chiếu bao nhiêu số.
- Báo: số dòng, các số tự tính và công thức, chỗ nào số liệu không ủng hộ điều đề bài nói, điểm chưa chắc.
- Commit trên nhánh `none-report`, không push. Không chạy huấn luyện, không tải dữ liệu.

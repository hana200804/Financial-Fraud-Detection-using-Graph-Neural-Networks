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

## Lượt 2

Kết quả HI-Medium đã có: mục **Kết quả N6** trong `docs/tasks/none/README.md` và các file `reports/none_final_*.csv`. Cả bảy giả thuyết đạt điều kiện đã khóa. Vẫn chỉ sửa `docs/none.md`, tối đa 190 dòng. Claude đã rút bảng N4 còn 4 dòng, giữ nguyên như vậy.

1. **Mở đầu.** Viết lại thành câu trả lời chung cho cả hai bộ, 4–5 câu, người chưa biết gì đọc hiểu ngay. Trả lời đúng ba vế của câu hỏi: mô hình kém, thiếu thông tin, hay không thể tìm. Khoảng một phần ba không tách được bằng các cột đang có; khoảng một nửa thì thiếu thông tin, thêm lịch sử dài giúp tìm gần gấp đôi nhưng vẫn rất ít; phần còn lại là quá hiếm. Mô hình học ngay trên những ngày nó chấm cũng chỉ nhỉnh hơn một chút, nên đổi mô hình không phải chỗ cần sửa trước.
2. **Kiểm tra trên HI-Medium (N6).** Nói trước vì sao tin được: cấu hình khóa trước khi tải, chạy một lần, năm seed. Điền cột kết quả của M1–M7 bằng số và khoảng tin cậy. Sau bảng, nói thẳng các điểm yếu:
   - M5 đạt nhưng chỉ thêm 1,6 khoản và mất khoảng 10 vụ.
   - M6 chỉ tăng 4,7% khi đếm vụ bắt đầu từ ngày 6, và ở 20–100 lượt, `minute_life` mở được ít vụ hơn trong chính ngày vụ bắt đầu (`none_final_attempts.csv`, dòng `first_day`).
   - Khi so số tìm được giữa hai bộ, nhắc rằng HI-Medium có gấp 4 lần giao dịch mỗi ngày. 500 lượt ở đó ứng với khoảng 125 lượt trên HI-Small: 4,2% so với 3,7% ở K = 100. Hãy tự tính lại hai số này từ `none_final_runs.csv` và `none_runs.csv` trước khi viết.
3. **Dấu vết tiền bẩn (N3).** Viết lại mục này cho cả hai bộ. Số chung là 2,0% trên HI-Small và 22,9% trên HI-Medium. Giải thích bằng `none_trail_kinds.csv` và `none_final_trail_kinds.csv`: gần hết chênh lệch đến từ các tài khoản trả lớn, nơi khoản sạch và khoản bẩn có dấu vết như nhau. Ghi rõ phép đếm theo loại được thêm sau khi đã thấy số.
4. **Mục "Phát hiện sau khi xem kết quả".** Thêm một câu dẫn sang M6, vì điều này đã được kiểm tra trên HI-Medium.
5. **Hình.** Chèn `figures/none_kinds.png` vào mục ba loại giao dịch, `figures/none_lottery.png` vào đoạn tài khoản trả nhiều, `figures/none_found.png` vào mục N4. Mỗi hình có chữ thay thế và một câu nói nên nhìn vào đâu. Các hình nằm trên nhánh `none-figures`, Claude sẽ gộp sau.
6. **Hạn chế.** Thêm: HI-Small và HI-Medium do cùng một bộ sinh dữ liệu và cùng tỷ lệ rửa tiền cao, nên đây là kiểm tra lặp lại, chưa phải kiểm tra trên dữ liệu thật. HI-Medium đã dùng hết.
7. **Ngân hàng thật rút ra điều gì.** Cập nhật bằng M6 và M7. M7 là việc rẻ nhất có lợi rõ nhất: mỗi tài khoản tối đa một giao dịch mỗi ngày, tăng 11–23% số vụ ở 20–100 lượt.

Khi xong: đối chiếu lại mọi số mới với CSV bằng một đoạn Python không lưu vào repo, commit trên `none-report`, không push, rồi báo số lượng đã đối chiếu và chỗ nào đề bài nói khác số liệu.

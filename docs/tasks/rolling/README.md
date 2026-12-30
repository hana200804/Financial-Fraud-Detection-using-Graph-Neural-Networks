# Huấn luyện lại sau từng bước thời gian

**Câu hỏi:** E05 gần như mất tác dụng từ bước 43. Nếu nhãn mới được trả về sau mỗi bước và mô hình được huấn luyện lại, chất lượng có hồi phục không?

Báo cáo để ngỏ câu hỏi này ở mục hạn chế. Weber et al. (2019) đã thử với Random Forest và thấy mô hình vẫn không phát hiện ổn định. Ở đây thử với chính mô hình đang phục vụ.

Đây là **phân tích bổ sung sau khi tập test đã mở**. Dù kết quả ra sao, E05, ngưỡng, 13 cặp so sánh đã khóa và mọi số đã công bố đều giữ nguyên.

## Phân công

| Phần | Người làm | Đề bài |
|---|---|---|
| Script, test, lượt chạy trên GitHub Actions | Gemini | [gemini-rolling.md](gemini-rolling.md) |
| Hình và phần viết trong báo cáo | Gemini | giao sau khi có kết quả |
| Giao thức, duyệt, chạy, nghiệm thu, mở PR | Claude | (file này) |

## Giao thức (khóa trước khi chạy)

Chấm từng bước `t` từ 35 đến 49. Ba cách dùng nhãn:

| Tên trong CSV | Huấn luyện | Dừng sớm và chọn ngưỡng | Chấm |
|---|---|---|---|
| `E05` | bước 1–29 | bước 30–34 | mọi bước 35–49, như đã công bố |
| `E05/retrain` | bước 1 đến `t − 6` | bước `t − 5` đến `t − 1` | bước `t` |
| `E05/refit` | bước 1 đến `t − 1`, số cây lấy từ `E05/retrain` | ngưỡng lấy từ `E05/retrain` | bước `t` |

- `E05/retrain` giữ đúng cách làm của E05, chỉ dời khoảng bước. Ở bước 35 nó chính là E05.
- `E05/refit` tồn tại vì `E05/retrain` phải để riêng 5 bước mới nhất cho validation, nên mô hình chỉ học được từ bước 43 khi chấm bước 49. `E05/refit` học cả các bước mới nhất, là cách có lợi nhất cho việc huấn luyện lại.
- **Nhãn có ngay sau mỗi bước.** Ngoài thực tế điều tra mất thời gian, nên đây là trường hợp lạc quan nhất.
- Đặc trưng, siêu tham số và 5 seed giữ như E05. Không tuning, không thử thêm biến thể sau khi xem kết quả.
- Khi chấm bước `t`, không dùng nhãn hay đặc trưng của bước `t` trở đi để huấn luyện, dừng sớm hoặc chọn ngưỡng.

## Cách kết luận (khóa trước khi chạy)

- **Chỉ số chính:** hiệu F1 của `E05/refit` trừ `E05` trên các bước 43–49, gộp mọi giao dịch, KTC 95% bằng bootstrap ghép cặp có sẵn (1.000 mẫu, seed 42). Chỉ nói "có giúp" khi cả khoảng nằm trên 0, và luôn ghi kèm mức F1 tuyệt đối.
- AP từng bước dùng để mô tả. AP gộp của hai cách huấn luyện lại trộn điểm từ nhiều mô hình khác nhau, nên chỉ để tham khảo.
- Từ bước 43 chỉ có 169 giao dịch illicit, riêng bước 45 và 46 có 5 và 2. Số từng bước ở đoạn này dao động mạnh, không kết luận từ một bước riêng lẻ.

## Kiểm tra bắt buộc

- `E05` trong thí nghiệm này phải khớp từng bước với `reports/final_test_by_step.csv`, lệch không quá 0,0001. Lệch hơn thì script dừng, không ghi kết quả.
- Test tự động chứng minh không lần huấn luyện nào chạm tới bước đang chấm hoặc bước sau đó.

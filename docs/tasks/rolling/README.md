# Huấn luyện lại sau từng bước thời gian

**Câu hỏi:** E05 gần như mất tác dụng từ bước 43. Nếu nhãn mới được trả về sau mỗi bước và mô hình được huấn luyện lại, chất lượng có hồi phục không?

Báo cáo để ngỏ câu hỏi này ở mục hạn chế. Weber et al. (2019) đã thử với Random Forest và thấy mô hình vẫn không phát hiện ổn định. Ở đây thử với chính mô hình đang phục vụ.

Đây là **phân tích bổ sung sau khi tập test đã mở**. Dù kết quả ra sao, E05, ngưỡng, 13 cặp so sánh đã khóa và mọi số đã công bố đều giữ nguyên.

## Phân công

| Phần | Người làm | Đề bài |
|---|---|---|
| Script, test, lượt chạy trên GitHub Actions | Gemini | [gemini-rolling.md](gemini-rolling.md) |
| Hình và phần viết trong báo cáo | Gemini | [gemini-report.md](gemini-report.md) |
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

## Kết quả (nghiệm thu 31/12/2026)

[Lượt chạy](https://github.com/hana200804/Financial-Fraud-Detection-using-Graph-Neural-Networks/actions/runs/52782584355) trên GitHub Actions mất khoảng 10 phút. `E05` khớp số đã công bố ở mọi bước và mọi seed, lệch 0.

| Từ bước 43 (169 illicit), trung bình 5 seed | F1 | Bắt được | Cảnh báo có nhãn |
|---|---:|---:|---:|
| `E05` | 0,037 | 5,4 | 126,6 |
| `E05/retrain` | 0,182 | 23,8 | 91,2 |
| `E05/refit` | 0,478 | 71,6 | 130,6 |

**Chỉ số chính:** `E05/refit − E05` là +0,441 F1, KTC 95% [+0,373, +0,505]. Cả khoảng nằm trên 0, nên theo quy tắc đã khóa: huấn luyện lại **có giúp**.

**Nhưng sự hồi phục đến muộn.** Số illicit bắt được từng bước:

| Bước | 43 | 44 | 45 | 46 | 47 | 48 | 49 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tổng số | 24 | 24 | 5 | 2 | 22 | 36 | 56 |
| `E05` | 0,0 | 3,4 | 0,0 | 1,0 | 0,0 | 0,0 | 1,0 |
| `E05/refit` | 0,0 | 3,0 | 0,0 | 1,0 | 0,0 | 12,4 | 55,2 |

- Trong 71,6 giao dịch bắt được, 67,6 thuộc bước 48 và 49. Ở bước 43–47, huấn luyện lại không tốt hơn giữ nguyên.
- Tới bước 48, mô hình mới có 77 ví dụ illicit từ sau biến động. Có thể đây là lý do, nhưng thí nghiệm này không chứng minh điều đó.
- KTC lấy mẫu lại giao dịch trong các bước đã quan sát. Nó không cho biết kết quả có lặp lại ở một biến động khác hay không.
- Trước bước 43, `E05/refit` cũng cao hơn: F1 0,885 so với 0,820.

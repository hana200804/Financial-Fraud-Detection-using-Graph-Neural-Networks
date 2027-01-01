# Vì sao FinGuard bỏ sót các giao dịch rửa tiền ngoài vụ?

Trên HI-Small, câu trả lời tùy vào kiểu giao dịch. Với các tài khoản trả rất nhiều khoản, mô hình học riêng xếp hạng gần như khi nhãn bị xáo trộn, và mọi khoản `NONE` đều có giao dịch hợp lệ trùng thông tin thanh toán. Với các khoản ACH một lần, thêm lịch sử giúp tìm được nhiều hơn, nhưng phần lớn vẫn lọt khỏi danh sách mở. Nhóm còn lại có dấu hiệu phân biệt khi học riêng, song các giao dịch cần tìm quá hiếm nên số mở được vẫn ít. [AUC theo loại](../reports/none_within.csv) · [Bản sao](../reports/none_twins.csv) · [Số tìm được](../reports/none_comparisons.csv)

## Nhóm `NONE` là gì?

`NONE` là giao dịch mang nhãn rửa tiền nằm ngoài mọi vụ được mô tả trong tệp của IBM. Ở bước cuối của quá trình mô phỏng, tiền bẩn được chi vào những việc trông bình thường. Ví dụ, một công ty dùng tiền vừa nhận từ đường dây rửa tiền để trả lương. Nhân viên vẫn nhận khoản lương như thường lệ, còn bộ dữ liệu gắn nhãn rửa tiền cho giao dịch vì nguồn tiền. [Bài gốc của IBM, mục 3.3, 3.4 và Bảng 8](https://arxiv.org/html/2306.16424v3)

## Ba loại giao dịch, ba kết quả (N1, N2)

Loại được xác định tại phút chấm. Tài khoản đã trả hơn 1.000 khoản kể từ ngày đầu được xếp vào nhóm trả nhiều trước. Sau đó mới xét nhóm ACH một lần, tức chuyển khoản qua hệ thống thanh toán bù trừ khi người gửi chưa từng trả cho người nhận này và chưa từng trả đúng số tiền đó. Các khoản khác vào nhóm còn lại. [Giao thức](tasks/none/README.md#giao-thức) · [Số liệu theo loại](../reports/none_kinds.csv)

AUC đo khả năng xếp một khoản `NONE` lên trên một khoản hợp lệ bất kỳ. Giá trị quanh 0,5 tương ứng với xếp ngẫu nhiên. Phép học riêng theo loại bỏ các giao dịch thuộc vụ được mô tả. Tỷ lệ `NONE` trong bảng tính trên tất cả giao dịch của loại đó. Hai cột cuối cho biết số `NONE` mở được với mô hình phụ `none_both`, trung bình qua năm lần chạy với các giá trị khởi tạo ngẫu nhiên khác nhau (seed). `K` là số lượt mở mỗi ngày trong năm ngày chấm. [AUC theo loại](../reports/none_within.csv) · [Số liệu theo loại](../reports/none_kinds.csv) · [Số tìm được](../reports/none_runs.csv)

| Loại | Tổng giao dịch | Số `NONE` | Tỷ lệ `NONE` | AUC nhãn thật | AUC nhãn xáo trộn (trung bình) | K = 100 | K = 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tài khoản trả nhiều (`big_payer`) | 229.128 | 304 | 0,133% | 0,488 | 0,499 | 0,0 | 0,0 |
| ACH một lần (`one_off`) | 86.376 | 528 | 0,611% | 0,955 | 0,493 | 31,0 | 156,6 |
| Còn lại (`other`) | 1.994.901 | 128 | 0,006% | 0,999 | 0,473 | 4,2 | 21,8 |

[Nhãn theo loại](../reports/none_kinds.csv) · [AUC và nhãn xáo trộn](../reports/none_within.csv) · [Kết quả từng lần chạy](../reports/none_runs.csv)

**Tài khoản trả nhiều.** Một bản sao hợp lệ là khoản có cùng tài khoản gửi, tài khoản nhận, số tiền và hình thức thanh toán nhưng mang nhãn hợp lệ. Cả 304 khoản `NONE` trong nhóm đều có ít nhất một bản sao như vậy ở một phút sớm hơn. Hai khoản trùng các cột này sẽ được cho cùng điểm nếu mô hình chỉ có những cột ấy. Mô hình học riêng còn thử cả lịch sử và thông tin chủ tài khoản, với AUC gần mức xáo nhãn. “Xổ số” mô tả kết quả phân biệt từng khoản với các cột và mô hình đã thử. Kiểm định chi bình phương giữa các tài khoản trả nhiều cho p = 0,036, nên tỷ lệ `NONE` vẫn có thể khác nhau giữa các tài khoản. [Bản sao](../reports/none_twins.csv) · [Từng tài khoản trả nhiều](../reports/none_big_payers.csv) · [AUC theo loại](../reports/none_within.csv)

**ACH một lần và nhóm còn lại.** AUC cao cho thấy mô hình học riêng nhận ra dấu hiệu ở cả hai nhóm. Dù AUC của nhóm còn lại cao hơn, tỷ lệ `NONE` rất thấp làm cho ngay cả phần đầu danh sách cũng có nhiều giao dịch hợp lệ. Số mở được ở hai mức ngân sách trong bảng là kết quả của hàng đợi chung cho cả ba loại. [AUC theo loại](../reports/none_within.csv) · [Kết quả từng lần chạy](../reports/none_runs.csv)

## Mô hình kém hay thiếu thông tin? (N2)

Mô hình dùng trong phép thử thực tế chỉ học từ các ngày trước ngày chấm. Mô hình trần chủ ý chia các giao dịch của chính những ngày chấm thành các phần ngẫu nhiên, học trên các phần khác rồi chấm phần giữ lại. Cả hai dùng cùng seed. Mô hình trần có thêm nhãn từ cùng kỳ, kể cả từ những ngày sau thời điểm chấm. Phép thử này giúp đo tín hiệu trong các cột với cách học đã thử. Khi vận hành, các nhãn đó chưa có. [Giao thức](tasks/none/README.md#giao-thức) · [So sánh mô hình trần](../reports/none_ceiling.csv)

AP (`average precision`) đo mức độ các khoản `NONE` tập trung ở đầu bảng xếp hạng qua nhiều ngưỡng điểm. Mỗi ô dưới đây ghi **chỉ học từ ngày trước / mô hình trần**.

| Mô hình phụ | AP | Số `NONE`, K = 100 | Số `NONE`, K = 500 |
| --- | ---: | ---: | ---: |
| Cũ (`none`) | 0,014 / 0,016 | 13,0 / 15,0 | 63,0 / 76,0 |
| Thêm lịch sử dài (`none_life`) | 0,042 / 0,041 | 42,0 / 40,0 | 177,0 / 175,0 |
| Thêm thông tin chủ (`none_owner`) | 0,042 / 0,046 | 37,0 / 38,0 | 168,0 / 183,0 |
| Thêm cả hai (`none_both`) | 0,049 / 0,055 | 38,0 / 45,0 | 179,0 / 190,0 |

[Kết quả cùng seed](../reports/none_ceiling.csv)

Với cả hai khối thông tin mới, học trong kỳ chấm chỉ đưa AP từ 0,049 lên 0,055. Ở mức rộng nhất, mô hình trần mở được 190,0 trong 960 khoản `NONE`. Riêng khi chỉ thêm lịch sử dài, mô hình trần còn mở được ít hơn mô hình chỉ học từ ngày trước ở cả hai mức trong bảng. Chênh lệch nhỏ này cho thấy thêm nhãn cùng kỳ vẫn để lại phần lớn điểm mù. [So sánh mô hình trần](../reports/none_ceiling.csv)

## Dấu vết tiền bẩn (N3)

Chỉ 19 trong 960 khoản `NONE` có tài khoản gửi từng nhận một giao dịch mang nhãn rửa tiền ở phút trước đó hoặc sớm hơn. Khi xét mọi tài khoản của cùng chủ, số này lên 144, tức 15,0%. Dấu vết theo chủ cũng xuất hiện ở 15,3% giao dịch hợp lệ. Đây là phép đối chiếu dùng nhãn thật trong dữ liệu mô phỏng. Ngay cả khi có đủ nhãn cũ, việc lần theo tiền đi vào vẫn bỏ qua phần lớn nhóm `NONE`. Dấu từng gửi tiền bẩn gặp ở 34,7% khoản `NONE`, đồng thời cũng gặp ở 10,5% giao dịch hợp lệ. [Dấu vết theo tài khoản và chủ](../reports/none_trail.csv)

## Trí nhớ dài và chủ tài khoản (N4)

Lịch sử dài giữ các giao dịch từ ngày đầu thay vì chỉ giữ 72 giờ gần nhất. Thông tin về chủ nối các tài khoản cùng người hoặc tổ chức. Cả hai chỉ dùng giao dịch ở các phút trước phút chấm. Dưới đây là số khoản `NONE` mở được trên cả kỳ, trung bình qua năm seed. [Giao thức](tasks/none/README.md#giao-thức) · [Kết quả từng lần chạy](../reports/none_runs.csv)

| Mô hình phụ | K lượt/ngày | Tổng `NONE` | Tài khoản trả nhiều | ACH một lần | Còn lại |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cũ | 20 | 2,0 | 0,0 | 1,0 | 1,0 |
| Cũ | 50 | 6,8 | 0,0 | 5,0 | 1,8 |
| Cũ | 100 | 13,4 | 0,0 | 10,8 | 2,6 |
| Cũ | 200 | 23,6 | 0,0 | 19,2 | 4,4 |
| Cũ | 500 | 56,6 | 0,0 | 47,2 | 9,4 |
| Lịch sử dài | 20 | 8,4 | 0,0 | 6,8 | 1,6 |
| Lịch sử dài | 50 | 16,4 | 0,0 | 14,2 | 2,2 |
| Lịch sử dài | 100 | 35,2 | 0,0 | 30,0 | 5,2 |
| Lịch sử dài | 200 | 72,6 | 0,0 | 62,0 | 10,6 |
| Lịch sử dài | 500 | 172,6 | 0,0 | 151,2 | 21,4 |
| Chủ tài khoản | 20 | 6,6 | 0,0 | 5,6 | 1,0 |
| Chủ tài khoản | 50 | 15,6 | 0,0 | 13,4 | 2,2 |
| Chủ tài khoản | 100 | 32,0 | 0,0 | 28,8 | 3,2 |
| Chủ tài khoản | 200 | 64,0 | 0,0 | 58,6 | 5,4 |
| Chủ tài khoản | 500 | 167,6 | 0,0 | 151,4 | 16,2 |
| Cả hai | 20 | 8,6 | 0,0 | 7,2 | 1,4 |
| Cả hai | 50 | 19,8 | 0,0 | 17,0 | 2,8 |
| Cả hai | 100 | 35,2 | 0,0 | 31,0 | 4,2 |
| Cả hai | 200 | 70,2 | 0,0 | 62,6 | 7,6 |
| Cả hai | 500 | 178,4 | 0,0 | 156,6 | 21,8 |

[Kết quả từng lần chạy](../reports/none_runs.csv) · [So sánh và khoảng tin cậy theo loại](../reports/none_comparisons.csv)

Mỗi cách thêm thông tin đạt quy tắc N4 so với mô hình cũ ở mọi mức `K` khi tính cả nhóm `NONE` hoặc chỉ tính ACH một lần. Quy tắc yêu cầu tăng ít nhất 5% và cận dưới khoảng tin cậy 95% lớn hơn 0. Phần tăng tập trung ở ACH một lần. Riêng nhóm còn lại ở K = 200, cận dưới của phép so khi thêm cả hai khối làm tròn thành 0,0. CSV đánh dấu đạt vì giá trị lưu là một số dương rất nhỏ. [Giao thức](tasks/none/README.md#giao-thức) · [So sánh theo loại](../reports/none_comparisons.csv)

Ở K = 100, trung bình phải mở khoảng 37 giao dịch để gặp một khoản `NONE` với mô hình cũ, 14 với lịch sử dài, 16 với thông tin chủ và 14 khi có cả hai. Hai cách dùng lịch sử dài cùng tìm được 35,2 khoản ở mức này. Phép so N4 đối chiếu từng cách với mô hình cũ, nên kết quả này chưa đo được lợi ích riêng của việc thêm thông tin chủ khi đã có lịch sử dài. [Kết quả từng lần chạy](../reports/none_runs.csv) · [Các cặp so sánh](../reports/none_comparisons.csv)

## Có đáng dành lượt mở cho mô hình phụ? (N5)

Tỷ lệ 5% lượt mở cho `none_both` được chọn trên ngày 6–8 rồi đem so với hàng đợi chỉ dùng `minute` trên ngày 9–10. Với 100 lượt mỗi ngày, số `NONE` tăng từ 0,0 lên 1,2. Khoảng tin cậy 95% của phần tăng là từ 0,2 đến 2,4 khoản. Số vụ chạm được giảm từ 76,0 xuống 74,0, tức khoảng 2,6%, trong giới hạn 5%. Quy tắc R3 còn yêu cầu số `NONE` tăng ít nhất 5% và cận dưới khoảng tin cậy lớn hơn 0. Phép thử đạt ở mức này, với lợi ích trung bình chỉ hơn một khoản trong hai ngày. Ở K = 20 và 50, cận dưới vẫn bằng 0. [Kết quả theo tỷ lệ](../reports/none_split_shares.csv) · [So sánh trên ngày xác nhận](../reports/none_split_comparisons.csv) · [R3 trong báo cáo trước](research.md#r3-lượt-mở-dành-cho-nhóm-bị-bỏ-sót-1)

## Phát hiện sau khi xem kết quả

Câu hỏi về số vụ được thêm sau khi đã xem kết quả. Mô hình chính có lịch sử dài (`minute_life`) chạm ít vụ hơn ở K = 20 và chạm nhiều vụ hơn từ K = 100 trở lên. Một vụ được tính khi có ít nhất một giao dịch của vụ được mở. Kết quả này là thăm dò trên HI-Small. [Cấu hình phép so thêm](../configs/none.yaml) · [Số vụ tìm được](../reports/none_attempts.csv)

| K lượt/ngày | Vụ với `minute` | Vụ với `minute_life` | Mức đổi số vụ | Điều kiện chưa đạt |
| --- | ---: | ---: | ---: | --- |
| 20 | 56,6 | 50,2 | −11,3% | Mức tăng số vụ và cận dưới khoảng tin cậy |
| 50 | 100,8 | 104,0 | +3,2% | Mức tăng số vụ và cận dưới khoảng tin cậy |
| 100 | 147,6 | 168,8 | +14,4% | Số `NONE` giảm từ 0,2 xuống 0,0 |
| 200 | 213,2 | 230,0 | +7,9% | Đạt cả ba điều kiện của nghiên cứu trước |
| 500 | 254,6 | 265,0 | +4,1% | Mức tăng số vụ dưới 5% |

[So sánh số vụ trên cả kỳ](../reports/none_attempts.csv) · [Quy tắc nghiên cứu trước](research.md#3-cách-làm)

## Kiểm tra trên HI-Medium (N6)

<!-- HI-Medium -->

| Mã | Giả thuyết và điều kiện kiểm tra | Kết quả |
| --- | --- | --- |
| M1 | Nhóm trả nhiều có AUC từ 0,45 đến 0,55 và ít nhất 90% có bản sao hợp lệ | |
| M2 | AP của mô hình trần `none_both` dưới 0,10 | |
| M3 | Thêm lịch sử dài cho mô hình phụ đạt quy tắc N4 ở K = 100 | |
| M4 | Thêm cả lịch sử dài và chủ tài khoản đạt quy tắc N4 ở K = 100 | |
| M5 | Dành 5% lượt cho `none_both` đạt quy tắc N5 ở K = 100 trên toàn kỳ | |
| M6 | Thêm lịch sử dài cho mô hình chính tăng ít nhất 5% số vụ, cận dưới khoảng tin cậy 95% lớn hơn 0 ở K = 500 | |
| M7 | Giới hạn mỗi tài khoản một giao dịch mỗi ngày tăng ít nhất 5% số vụ, cận dưới khoảng tin cậy 95% lớn hơn 0 ở cả K = 20, 50 và 100 | |

[Giao thức kiểm tra](tasks/none/README.md#giao-thức)

## Hạn chế

- HI-Small là dữ liệu mô phỏng đã dùng để phát triển. Cách máy sinh giao dịch và gắn nhãn có thể tạo ra dấu hiệu riêng của bộ dữ liệu.
- Phép thử biết chủ tài khoản trên mọi ngân hàng. Một ngân hàng thường chỉ biết chủ các tài khoản của mình.
- Kỳ chấm có năm ngày. Khoảng tin cậy lấy mẫu lại giao dịch hoặc vụ trong kỳ, nên chưa đo dao động giữa các kỳ khác.
- Ngưỡng 1.000 khoản là lựa chọn của nhóm nghiên cứu. Đổi ngưỡng có thể đổi thành phần của nhóm trả nhiều.
- Giới hạn phân biệt quan sát được chỉ áp dụng cho các cột và mô hình đã thử. Dữ liệu về nguồn tiền hoặc thông tin điều tra khác có thể đổi kết quả.

[Giao thức](tasks/none/README.md#giao-thức) · [Phạm vi của khoảng tin cậy](research.md#5-hạn-chế) · [Kết quả học riêng](../reports/none_within.csv)

## Ngân hàng thật rút ra điều gì?

Có thể thử giữ lịch sử dài hơn để nhận ra các khoản chi khác thường đối với từng tài khoản, rồi đo số phát hiện trên mỗi lượt mở.
Với tài khoản chi trả số lượng lớn, thông tin về nguồn tiền là hướng đáng kiểm tra khi mẫu thanh toán lặp lại.
Trước khi dành lượt mở riêng cho mô hình phụ, ngân hàng cần đo cả số giao dịch tìm thêm và số vụ có thể bị bỏ qua. [So sánh thông tin mới](../reports/none_comparisons.csv) · [Bản sao hợp lệ](../reports/none_twins.csv) · [Chia lượt mở](../reports/none_split_comparisons.csv)

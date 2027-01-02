# Vì sao FinGuard bỏ sót các giao dịch rửa tiền ngoài vụ?

**Trả lời ngắn:** phần lớn nhiều khả năng là vì thiếu thông tin, còn khoảng một phần ba thì không tách được. Cho cùng loại mô hình học thêm nhãn cũng chỉ giúp chút ít. Kết quả giống nhau trên HI-Small và HI-Medium, hai bộ dữ liệu ngân hàng mô phỏng của IBM. Bộ sau có nhiều giao dịch mỗi ngày hơn khoảng 4 lần.

- **Khoảng một phần ba không tách được.** Chúng nằm trong 15 tài khoản chi trả rất nhiều khoản. Khoản bẩn nào cũng có một khoản sạch giống hệt, và mô hình học riêng cho nhóm này chỉ xếp gần như ngẫu nhiên.
- **Hơn một nửa thiếu thông tin.** Đây là các khoản chuyển một lần qua ACH, hệ thống thanh toán bù trừ giữa các ngân hàng ở Mỹ. Mô hình cũ chỉ nhớ 72 giờ gần nhất. Khi một mô hình phụ, học riêng để tìm `NONE`, được nhớ lâu hơn, số khoản loại này tìm được tăng hơn gấp đôi, nhưng vẫn rất ít.
- **Phần còn lại quá hiếm.** Mô hình thấy được dấu hiệu, nhưng khoảng 15.000 giao dịch mới có một khoản cần tìm.
- **Học thêm nhãn không gỡ được điểm mù.** Mô hình được học cả nhãn của chính những ngày nó chấm cũng chỉ nhỉnh hơn một chút.
- **Chưa thấy đổi sang mạng đồ thị giúp thêm.** Trên HI-Small, với cùng nguồn dữ liệu và 100 lượt xem mỗi ngày, mạng đồ thị (GNN) tìm được trung bình 35,0 khoản, còn XGBoost 35,2. Ghép hai mô hình cũng không hơn. Phép thử này mới là thăm dò, chưa kiểm tra lại trên bộ khác.

[Phân loại trên HI-Small](../reports/none_kinds.csv) · [Phân loại trên HI-Medium](../reports/none_final_kinds.csv) · [So sánh lịch sử dài](../reports/none_final_comparisons.csv) · [Mô hình trần trên HI-Small](../reports/none_ceiling.csv) · [Mô hình trần trên HI-Medium](../reports/none_final_ceiling.csv) · [So sánh với GNN](../reports/none_gnn_comparisons.csv)

## Nhóm `NONE` là gì?

IBM kèm theo dữ liệu một tệp mô tả từng vụ rửa tiền, gồm những giao dịch nào và đi theo kiểu gì. `NONE` là giao dịch mang nhãn rửa tiền nhưng không nằm trong vụ nào của tệp đó. Ở bước cuối của quá trình mô phỏng, tiền bẩn được chi vào những việc trông bình thường. Ví dụ, một công ty dùng tiền vừa nhận từ đường dây rửa tiền để trả lương. Nhân viên vẫn nhận khoản lương như thường lệ, còn bộ dữ liệu gắn nhãn rửa tiền cho giao dịch vì nguồn tiền. [Bài gốc của IBM, mục 3.3, 3.4 và Bảng 8](https://arxiv.org/html/2306.16424v3)

Hiện tượng này đã có người báo cáo trước. [Egressy và cộng sự (AAAI 2024)](https://arxiv.org/abs/2306.11586), phụ lục I, cho biết nhóm này chiếm 38% khoản rửa tiền ở HI-Small, 71% ở LI-Small, và các GNN của họ gần như không tìm ra khoản nào. Báo cáo này đi tiếp một bước: tìm hiểu vì sao.

## Ba loại giao dịch, ba kết quả (N1, N2)

Loại được xác định tại phút chấm, tức lúc giao dịch đến và được mô hình cho điểm. Tài khoản đã trả hơn 1.000 khoản kể từ ngày đầu được xếp vào nhóm trả nhiều trước. Sau đó mới xét nhóm ACH một lần, tức chuyển khoản qua hệ thống thanh toán bù trừ khi người gửi chưa từng trả cho người nhận này và chưa từng trả đúng số tiền đó. Các khoản khác vào nhóm còn lại. [Giao thức](tasks/none/README.md#giao-thức) · [Số liệu theo loại](../reports/none_kinds.csv)

AUC đo khả năng xếp một khoản `NONE` lên trên một khoản hợp lệ bất kỳ. Giá trị quanh 0,5 tương ứng với xếp ngẫu nhiên. Phép học riêng theo loại bỏ các giao dịch thuộc vụ được mô tả. Bảng dùng số liệu HI-Small. Tỷ lệ `NONE` tính trên tất cả giao dịch của từng loại. Hai cột AUC đến từ mô hình học riêng cho từng loại, chạy một lần với seed 42 (số khởi tạo ngẫu nhiên) và chia các giao dịch của ngày 6–10 thành 5 phần để học và chấm chéo. Cột xáo trộn là trung bình của 5 lần xáo nhãn. Hai cột cuối cho biết số `NONE` mở được với `none_both`, mô hình phụ học riêng để tìm `NONE`, có thêm lịch sử dài và thông tin chủ tài khoản. Hai cột này là trung bình của năm seed. `K` là số giao dịch chuyên viên mở xem mỗi ngày, gọi là lượt mở, trong năm ngày chấm 6–10. [AUC theo loại](../reports/none_within.csv) · [Số liệu theo loại](../reports/none_kinds.csv) · [Số tìm được](../reports/none_runs.csv)

| Loại | Tổng giao dịch | Số `NONE` | Tỷ lệ `NONE` | AUC nhãn thật | AUC nhãn xáo trộn (trung bình) | K = 100 | K = 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tài khoản trả nhiều (`big_payer`) | 229.128 | 304 | 0,133% | 0,488 | 0,499 | 0,0 | 0,0 |
| ACH một lần (`one_off`) | 86.376 | 528 | 0,611% | 0,955 | 0,493 | 31,0 | 156,6 |
| Còn lại (`other`) | 1.994.901 | 128 | 0,006% | 0,999 | 0,473 | 4,2 | 21,8 |

[Nhãn theo loại](../reports/none_kinds.csv) · [AUC và nhãn xáo trộn](../reports/none_within.csv) · [Kết quả từng lần chạy](../reports/none_runs.csv)

![Biểu đồ thanh về tỷ trọng ba loại giao dịch NONE trên HI-Small và HI-Medium](figures/none_kinds.png)

Nhìn vào thanh ACH một lần dài nhất ở cả hai bộ và phần gạch chéo chỉ các khoản có bản sao hợp lệ. [Phân loại HI-Small](../reports/none_kinds.csv) · [Phân loại HI-Medium](../reports/none_final_kinds.csv) · [Bản sao HI-Small](../reports/none_twins.csv) · [Bản sao HI-Medium](../reports/none_final_twins.csv)

**Tài khoản trả nhiều.** Một bản sao hợp lệ là khoản có cùng tài khoản gửi, tài khoản nhận, số tiền và hình thức thanh toán nhưng mang nhãn hợp lệ. Cả 304 khoản `NONE` trong nhóm đều có ít nhất một bản sao như vậy ở một phút sớm hơn. Hai khoản trùng các cột này sẽ được cho cùng điểm nếu mô hình chỉ có những cột ấy. Mô hình học riêng còn thử cả lịch sử và thông tin chủ tài khoản, với AUC gần mức xáo nhãn. “Xổ số” mô tả kết quả phân biệt từng khoản với các cột và mô hình đã thử. Trên HI-Small, kiểm định chi bình phương giữa các tài khoản trả nhiều cho p = 0,036, nên tỷ lệ `NONE` vẫn có thể khác nhau giữa các tài khoản. Cùng phép kiểm định trên HI-Medium cho p = 0,151. [Bản sao](../reports/none_twins.csv) · [Từng tài khoản trả nhiều](../reports/none_big_payers.csv) · [AUC theo loại](../reports/none_within.csv)

![Biểu đồ điểm về tỷ lệ NONE và số giao dịch của từng tài khoản chi trả lớn trên hai bộ dữ liệu](figures/none_lottery.png)

So vị trí từng tài khoản với đường tỷ lệ chung và dải dao động dự kiến nếu các tài khoản cùng tỷ lệ. [Tài khoản trên HI-Small](../reports/none_big_payers.csv) · [Tài khoản trên HI-Medium](../reports/none_final_big_payers.csv)

**ACH một lần và nhóm còn lại.** AUC cao cho thấy mô hình học riêng nhận ra dấu hiệu ở cả hai nhóm. Dù AUC của nhóm còn lại cao hơn, tỷ lệ `NONE` rất thấp làm cho ngay cả phần đầu danh sách cũng có nhiều giao dịch hợp lệ. Số mở được ở hai mức ngân sách trong bảng là kết quả của hàng đợi chung cho cả ba loại. [AUC theo loại](../reports/none_within.csv) · [Kết quả từng lần chạy](../reports/none_runs.csv)

## Mô hình kém hay thiếu thông tin? (N2)

Mô hình dùng trong phép thử thực tế chỉ học từ các ngày trước ngày chấm. Mô hình trần chủ ý chia các giao dịch của chính những ngày chấm thành các phần ngẫu nhiên, học trên các phần khác rồi chấm phần giữ lại. Cả hai chạy một lần, cùng seed 42. Mô hình trần có thêm nhãn từ cùng kỳ, kể cả từ những ngày sau thời điểm chấm. Phép thử này giúp đo tín hiệu trong các cột với cách học đã thử. Khi vận hành, các nhãn đó chưa có.

Hai mô hình còn khác nhau ở số cây. Mô hình trần luôn dùng 200 cây. Mô hình thực tế tự dừng khi kết quả trên ngày kiểm tra thôi tăng, với `none_both` thường là khoảng 88 cây trên HI-Small và 251 cây trên HI-Medium (trung vị của 25 lần học, lấy từ log). Vì vậy phần chênh lệch không chỉ đến từ nhãn cùng kỳ, và mô hình trần không phải giới hạn trên của mọi mô hình. [Số cây trên HI-Small](../reports/none_trees.csv) · [Số cây trên HI-Medium](../reports/none_final_trees.csv) · [Giao thức](tasks/none/README.md#giao-thức) · [So sánh mô hình trần](../reports/none_ceiling.csv)

AP (`average precision`) đo mức độ các khoản `NONE` tập trung ở đầu bảng xếp hạng qua nhiều ngưỡng điểm. Mỗi ô dưới đây ghi kết quả trên HI-Small theo thứ tự **chỉ học từ ngày trước / mô hình trần**.

| Mô hình phụ | AP | Số `NONE`, K = 100 | Số `NONE`, K = 500 |
| --- | ---: | ---: | ---: |
| Cũ (`none`) | 0,014 / 0,016 | 13 / 15 | 63 / 76 |
| Thêm lịch sử dài (`none_life`) | 0,042 / 0,041 | 42 / 40 | 177 / 175 |
| Thêm thông tin chủ (`none_owner`) | 0,042 / 0,046 | 37 / 38 | 168 / 183 |
| Thêm cả hai (`none_both`) | 0,049 / 0,055 | 38 / 45 | 179 / 190 |

[Kết quả cùng seed](../reports/none_ceiling.csv)

Với cả hai khối thông tin mới, học trong kỳ chấm chỉ đưa AP từ 0,049 lên 0,055. Ở mức rộng nhất, mô hình trần mở được 190 trong 960 khoản `NONE`. Riêng khi chỉ thêm lịch sử dài, mô hình trần còn mở được ít hơn mô hình chỉ học từ ngày trước ở cả hai mức trong bảng. Chênh lệch nhỏ này cho thấy với XGBoost và các cột hiện có, thêm nhãn cùng kỳ vẫn để lại phần lớn điểm mù. [So sánh mô hình trần](../reports/none_ceiling.csv)

## Dấu vết tiền bẩn (N3)

Trong nhóm `NONE`, tỷ lệ giao dịch có người gửi từng nhận tiền bẩn là 2,0% trên HI-Small và 22,9% trên HI-Medium. Phép đếm dùng nhãn thật của các giao dịch ở những phút trước. [Dấu vết trên HI-Small](../reports/none_trail.csv) · [Dấu vết trên HI-Medium](../reports/none_final_trail.csv)

Sau khi thấy chênh lệch, nhóm mới đếm lại theo loại giao dịch. Gần như toàn bộ phần tăng đến từ tài khoản chi trả lớn. Trên HI-Small, nhóm này có 0,0% khoản `NONE` mang dấu vết tiền đi vào. Trên HI-Medium, tỷ lệ là 61,8% ở khoản `NONE` và 62,4% ở khoản hợp lệ. Khi một tài khoản từng nhận tiền bẩn, các khoản nó trả sau đó đều có cùng dấu vết này. Với ACH một lần, hai bộ cho tỷ lệ gần nhau hơn, 3,2% và 3,7%. [Theo loại trên HI-Small](../reports/none_trail_kinds.csv) · [Theo loại trên HI-Medium](../reports/none_final_trail_kinds.csv)

## Trí nhớ dài và chủ tài khoản (N4)

Lịch sử dài giữ các giao dịch từ ngày đầu thay vì chỉ giữ 72 giờ gần nhất. Thông tin về chủ nối các tài khoản cùng người hoặc tổ chức. Cả hai chỉ dùng giao dịch ở các phút trước phút chấm. Dưới đây là số khoản `NONE` mở được trên cả kỳ ở HI-Small, trung bình qua năm seed. [Giao thức](tasks/none/README.md#giao-thức) · [Kết quả từng lần chạy](../reports/none_runs.csv)

| Mô hình phụ | K = 20 | K = 50 | K = 100 | K = 200 | K = 500 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cũ | 2,0 | 6,8 | 13,4 | 23,6 | 56,6 |
| Lịch sử dài | 8,4 | 16,4 | 35,2 | 72,6 | 172,6 |
| Chủ tài khoản | 6,6 | 15,6 | 32,0 | 64,0 | 167,6 |
| Cả hai | 8,6 | 19,8 | 35,2 | 70,2 | 178,4 |

[Kết quả từng lần chạy](../reports/none_runs.csv) · [So sánh và khoảng tin cậy theo loại](../reports/none_comparisons.csv)

![Biểu đồ đường về tỷ lệ NONE tìm được theo số lượt mở mỗi ngày trên hai bộ dữ liệu](figures/none_found.png)

So các đường dùng lịch sử dài với đường lịch sử ngắn ở cùng mức lượt mở, rồi so độ cao của chúng giữa hai bộ. Đường trần chỉ dùng một seed, còn các đường khác là trung bình năm seed, nên có chỗ đường trần nằm thấp hơn. [Lượt chạy trên HI-Small](../reports/none_runs.csv) · [Mô hình trần trên HI-Small](../reports/none_ceiling.csv) · [Lượt chạy trên HI-Medium](../reports/none_final_runs.csv) · [Mô hình trần trên HI-Medium](../reports/none_final_ceiling.csv)

Trên HI-Small, mỗi cách thêm thông tin đạt quy tắc N4 so với mô hình cũ ở mọi mức `K` khi tính cả nhóm `NONE` hoặc chỉ tính ACH một lần. Quy tắc yêu cầu tăng ít nhất 5% và cận dưới khoảng tin cậy 95% lớn hơn 0. Phần tăng tập trung ở ACH một lần: ở K = 100, loại này tăng từ 10,8 lên 30,0 khoản khi thêm lịch sử dài, còn tài khoản trả nhiều vẫn là 0 ở mọi mức. Riêng nhóm còn lại ở K = 200, phép so khi thêm cả hai khối không đạt vì cận dưới bằng đúng 0. Bản CSV đầu tiên ghi nhầm là đạt do sai số làm tròn khi cộng số lẻ. Cách tính đã được sửa, và ô đó là kết quả đạt/không đạt duy nhất bị ảnh hưởng trong các bảng. [Giao thức](tasks/none/README.md#giao-thức) · [So sánh theo loại](../reports/none_comparisons.csv)

Ở K = 100, trung bình phải mở khoảng 37 giao dịch để gặp một khoản `NONE` với mô hình cũ, 14 với lịch sử dài, 16 với thông tin chủ và 14 khi có cả hai. Hai cách dùng lịch sử dài cùng tìm được 35,2 khoản ở mức này. Phép so N4 đối chiếu từng cách với mô hình cũ, nên kết quả này chưa đo được lợi ích riêng của việc thêm thông tin chủ khi đã có lịch sử dài. [Kết quả từng lần chạy](../reports/none_runs.csv) · [Các cặp so sánh](../reports/none_comparisons.csv)

## Có đáng dành lượt mở cho mô hình phụ? (N5)

Trên HI-Small, tỷ lệ 5% lượt mở cho `none_both` được chọn trên ngày 6–8 rồi đem so với hàng đợi chỉ dùng `minute` trên ngày 9–10. Với 100 lượt mỗi ngày, số `NONE` tăng từ 0,0 lên 1,2. Khoảng tin cậy 95% của phần tăng là từ 0,2 đến 2,4 khoản. Số vụ chạm được giảm từ 76,0 xuống 74,0, tức khoảng 2,6%, trong giới hạn 5%. Quy tắc R3 còn yêu cầu số `NONE` tăng ít nhất 5% và cận dưới khoảng tin cậy lớn hơn 0. Phép thử đạt ở mức này, với lợi ích trung bình chỉ hơn một khoản trong hai ngày. Ở K = 20 và 50, cận dưới vẫn bằng 0. [Kết quả theo tỷ lệ](../reports/none_split_shares.csv) · [So sánh trên ngày xác nhận](../reports/none_split_comparisons.csv) · [R3 trong báo cáo trước](research.md#r3-lượt-mở-dành-cho-nhóm-bị-bỏ-sót-1)

## Phát hiện sau khi xem kết quả

Câu hỏi về số vụ được thêm sau khi đã xem kết quả. Mô hình chính có lịch sử dài (`minute_life`) chạm ít vụ hơn ở K = 20 và chạm nhiều vụ hơn từ K = 100 trở lên. Một vụ được tính khi có ít nhất một giao dịch của vụ được mở. Kết quả này là thăm dò trên HI-Small. Phép kiểm tra M6 dưới đây lặp lại so sánh trên HI-Medium với ngân sách đã khóa. [Cấu hình phép so thêm](../configs/none.yaml) · [Số vụ tìm được](../reports/none_attempts.csv)

| K lượt/ngày | Vụ với `minute` | Vụ với `minute_life` | Mức đổi số vụ | Điều kiện chưa đạt |
| --- | ---: | ---: | ---: | --- |
| 20 | 56,6 | 50,2 | −11,3% | Mức tăng số vụ và cận dưới khoảng tin cậy |
| 50 | 100,8 | 104,0 | +3,2% | Mức tăng số vụ và cận dưới khoảng tin cậy |
| 100 | 147,6 | 168,8 | +14,4% | Số `NONE` giảm từ 0,2 xuống 0,0 |
| 200 | 213,2 | 230,0 | +7,9% | Đạt cả ba điều kiện của nghiên cứu trước |
| 500 | 254,6 | 265,0 | +4,1% | Mức tăng số vụ dưới 5% |

[So sánh số vụ trên cả kỳ](../reports/none_attempts.csv) · [Quy tắc nghiên cứu trước](research.md#3-cách-làm)

## Kiểm tra trên HI-Medium (N6)

Cấu hình và điều kiện đạt được khóa trước khi tải HI-Medium. Phép kiểm tra chỉ chạy một lần. M3–M7 là trung bình của năm seed, còn M1 và M2 dùng một seed (42). Cả bảy giả thuyết đạt điều kiện đã khóa. Các khoảng trong ngoặc vuông là khoảng tin cậy 95% của phần chênh lệch, tính bằng số khoản `NONE` hoặc số vụ. [Cấu hình đã khóa](../configs/none_final.yaml) · [Giao thức và kết quả N6](tasks/none/README.md#giao-thức) · [Các lần chấm](../reports/none_final_runs.csv)

| Mã | Giả thuyết và điều kiện kiểm tra | Kết quả trên HI-Medium |
| --- | --- | --- |
| M1 | Nhóm trả nhiều có AUC từ 0,45 đến 0,55 và ít nhất 90% có bản sao hợp lệ | Đạt. AUC 0,502, so với 0,499 và 0,494 khi xáo nhãn. Cả 1.307 trong 1.307 khoản có bản sao hợp lệ. |
| M2 | AP của mô hình trần `none_both` dưới 0,10 | Đạt. AP của mô hình trần là 0,048, so với 0,045 khi chỉ học từ ngày trước. |
| M3 | Thêm lịch sử dài cho mô hình phụ đạt quy tắc N4 ở K = 100 | Đạt. 31,0 so với 17,0 khoản `NONE`, hiệu +14,0 [+6,2 đến +21,4]. |
| M4 | Thêm cả lịch sử dài và chủ tài khoản đạt quy tắc N4 ở K = 100 | Đạt. 29,2 so với 17,0 khoản `NONE`, hiệu +12,2 [+4,2 đến +20,4]. |
| M5 | Dành 5% lượt cho `none_both` đạt quy tắc N5 ở K = 100 trên toàn kỳ | Đạt. 1,8 so với 0,2 khoản `NONE`, hiệu +1,6 [+0,6 đến +3,0]. Số vụ giảm từ 270,8 xuống 260,4, tức 3,8%. |
| M6 | Thêm lịch sử dài cho mô hình chính tăng ít nhất 5% số vụ, cận dưới khoảng tin cậy 95% lớn hơn 0 ở K = 500 | Đạt. 892,0 so với 828,6 vụ, hiệu +63,4 [+38,6 đến +86,0], tức +7,7%. `NONE`: 0,8 so với 1,4. |
| M7 | Giới hạn mỗi tài khoản một giao dịch mỗi ngày tăng ít nhất 5% số vụ, cận dưới khoảng tin cậy 95% lớn hơn 0 ở cả K = 20, 50 và 100 | Đạt. Ở K = 20, 80,2 so với 71,0 vụ, +13,0% [+3,2 đến +15,6].<br>Ở K = 50, 181,2 so với 163,0 vụ, +11,2% [+9,2 đến +27,8].<br>Ở K = 100, 333,8 so với 270,8 vụ, +23,3% [+48,2 đến +78,2].<br>`NONE`: 0,2 so với 0,2 ở cả ba mức. |

[M1: AUC](../reports/none_final_within.csv) · [M1: Bản sao](../reports/none_final_twins.csv) · [M2](../reports/none_final_ceiling.csv) · [M3–M4](../reports/none_final_comparisons.csv) · [M5](../reports/none_final_split_comparisons.csv) · [M6](../reports/none_final_attempts.csv) · [M7](../reports/none_final_cap_comparisons.csv)

M5 đạt với lợi ích nhỏ. Trung bình trên cả kỳ, mô hình phụ giúp mở thêm 1,6 khoản `NONE` và hàng đợi chạm ít hơn 10,4 vụ. [Chia lượt mở](../reports/none_final_split_comparisons.csv)

Điều kiện M6 đã khóa chỉ xét số vụ. Cột `better` trong CSV còn xét số `NONE` nên ghi `False`. Ở K = 100, số vụ tăng từ 270,8 lên 290,4, tức 7,2%, nhưng khoảng tin cậy từ −0,8 đến +40,8 vụ nên chưa chắc chắn. Nếu chỉ đếm vụ bắt đầu từ ngày 6, mức tăng ở K = 500 còn 4,7%, dưới ngưỡng 5%. Khoảng tin cậy của phần tăng là từ +2,0 đến +40,2 vụ. Ở K = 20, 50 và 100, mô hình có lịch sử dài lần lượt chạm ít hơn 5,4, 16,0 và 12,2 vụ ngay trong ngày vụ bắt đầu. [Số vụ theo cách đếm](../reports/none_final_attempts.csv)

Hai mô hình chính được học tối đa 1.000 cây. Trên HI-Medium, `minute_life` chạm mức này mà chưa tự dừng ở 20 trong 25 lần học, còn `minute` là 3 trong 25. Mô hình có lịch sử dài vì vậy có thể chưa học xong, và phép thử chưa cho biết M6 sẽ ra sao nếu cho thêm cây. [Số cây trên HI-Medium](../reports/none_final_trees.csv)

M7 cần đọc cùng kết quả trước đó trên LI-Small, bộ chỉ có 84 vụ. Ở đó, giới hạn theo tài khoản có ích ở 20 và 50 lượt, nhưng ở 100 lượt thì gần như không đổi, 58,6 so với 57,6 vụ. Trên HI-Small, nó làm mất 7% số vụ ở 200 lượt và 13% ở 500 lượt. Lợi ích vì vậy tùy vào số vụ so với số lượt mở. Giới hạn tính cho cả tài khoản gửi và tài khoản nhận. Nếu không đủ giao dịch thỏa giới hạn, các lượt còn lại được lấp theo điểm. [LI-Small](../reports/research_final_r2_comparisons.csv) · [HI-Small](../reports/research_r2_policies.csv)

Trong cùng kỳ chấm, HI-Medium có khoảng gấp 4 lần số giao dịch mỗi ngày. Mở 500 lượt ở đó tương đương khoảng 125 lượt trên HI-Small nếu tính theo tỷ lệ giao dịch được mở. Để đối chiếu, mô hình phụ `none_both` tìm được 4,2% số khoản `NONE` ở K = 500 trên HI-Medium và 3,7% ở K = 100 trên HI-Small. [Quy mô HI-Small](../reports/none_kinds.csv) · [Quy mô HI-Medium](../reports/none_final_kinds.csv) · [Các lượt chạy trên HI-Small](../reports/none_runs.csv) · [Các lượt chạy trên HI-Medium](../reports/none_final_runs.csv)

## Thử mạng đồ thị (N7)

Các phần trên chỉ dùng XGBoost. Phần này hỏi liệu một loại mô hình khác có tìm thêm được khoản `NONE` không. XGBoost nhận những con số về lịch sử đã tính sẵn. Mạng đồ thị (GNN) đọc thẳng các giao dịch trước đó của người gửi và người nhận, rồi đọc tiếp các giao dịch trước của những giao dịch ấy. Cách chạy, điều kiện đạt và cách đọc kết quả được chốt trước khi GNN học lần đầu trên nhóm này. [Giao thức N7](tasks/none/README.md#n7-thử-mạng-đồ-thị-cho-nhóm-none) · [Cấu hình đã khóa](../configs/none_gnn.yaml)

Mỗi cặp so hai mô hình dùng cùng nguồn dữ liệu trên HI-Small, trung bình năm seed, trong 960 khoản `NONE`. Ở G1, mốc 72 giờ của GNN tính cho từng bước đọc. GNN đọc hai bước nên có thể nhìn xa tới 144 giờ, còn XGBoost chỉ tới 72 giờ. Điều kiện đạt là quy tắc N4: tăng ít nhất 5% và cận dưới khoảng tin cậy 95% lớn hơn 0.

| Phép so ở K = 100 | Có GNN | XGBoost | Hiệu và khoảng tin cậy 95% | Đạt |
| --- | ---: | ---: | --- | --- |
| G1 · Nhớ 72 giờ (với GNN là 72 giờ mỗi bước) | 12,8 | 13,4 | −0,6 [−6,4 đến +5,6] | Không |
| G2 · Có thêm lịch sử dài và chủ tài khoản (câu hỏi chính) | 35,0 | 35,2 | −0,2 [−10,0 đến +9,4] | Không |
| G3 · Ghép thứ hạng của GNN và XGBoost ở G2 | 34,4 | 35,2 | −0,8 [−6,8 đến +5,8] | Không |

[So sánh và khoảng tin cậy](../reports/none_gnn_comparisons.csv) · [Kết quả từng lần chạy](../reports/none_gnn_runs.csv)

![Biểu đồ đường về tỷ lệ NONE tìm được của XGBoost, GNN và cách ghép hai mô hình trên HI-Small](figures/none_gnn.png)

So hai đường bên dưới với nhau, rồi so ba đường bên trên với nhau: trong mỗi nhóm, các đường gần như chồng lên nhau. Khoảng cách lớn nằm giữa hai nhóm, tức giữa ít và nhiều thông tin. [Kết quả từng lần chạy](../reports/none_gnn_runs.csv)

**Chưa thấy đổi sang loại mô hình này giúp tìm thêm.** Không phép so nào đạt, ở cả năm mức `K`. Kết quả này phù hợp với N2, phần cho rằng cái thiếu nhiều khả năng là thông tin, nhưng tự nó chưa chứng minh được điều đó. [So sánh và khoảng tin cậy](../reports/none_gnn_comparisons.csv)

**GNN có nhiều thông tin tìm được 35,0 khoản, GNN 72 giờ được 12,8.** Nhận xét này được thêm sau khi xem kết quả. Hai bản không chỉ khác nhau ở lịch sử dài và chủ tài khoản. Bản có nhiều thông tin còn nhận thêm các cột đếm trong 72 giờ, và hai bản có cỡ mạng, tỷ lệ mẫu học được chọn riêng. Vì vậy không thể nói mức tăng đến từ riêng phần nào. [Kết quả từng lần chạy](../reports/none_gnn_runs.csv)

**Với tài khoản trả nhiều, GNN cũng xếp gần như ngẫu nhiên.** AUC của nhóm này, lấy trung bình theo ngày và seed, là 0,501, nằm trong khoảng 0,45–0,55 đã chốt trước (G4). Cả năm lượt đều không mở trúng khoản nào thuộc nhóm này, kể cả với 500 lượt mỗi ngày. [Kết quả từng lần chạy](../reports/none_gnn_runs.csv)

**Chưa thấy khác không có nghĩa là bằng nhau.** Khoảng tin cậy của G2 vẫn chứa khả năng GNN hơn 9,4 khoản, tức khoảng 27%. Khoảng này chỉ lấy mẫu lại các khoản `NONE` và giữ nguyên năm ngày, năm seed. Nếu lấy mẫu lại cả ngày lẫn seed từ bảng kết quả theo ngày, khoảng rộng ra thành −13,0 đến +14,4, và kết luận vẫn như cũ. Ngay cả khi GNN hơn 14,4 khoản, nó cũng chỉ tìm được khoảng 5% trong 960 khoản. [So sánh và khoảng tin cậy](../reports/none_gnn_comparisons.csv) · [Kết quả từng lần chạy](../reports/none_gnn_runs.csv)

**Ở K = 20, GNN tìm được ít hơn, nhưng chưa chắc là kém hơn.** Số tìm được là 4,6 so với 8,6, hiệu −4,0 [−7,4 đến −0,8]. Khi lấy mẫu lại cả ngày lẫn seed, khoảng thành −10,8 đến +1,2. AP của GNN cũng thấp hơn một chút, 0,045 so với 0,050. [So sánh và khoảng tin cậy](../reports/none_gnn_comparisons.csv) · [Kết quả từng lần chạy](../reports/none_gnn_runs.csv)

GNN được chọn trong bốn cấu hình nhỏ trên ngày 1–5, còn XGBoost giữ tham số cũ, nên GNN có nhiều cơ hội chỉnh hơn. Dù vậy, bước chọn này khá nhiễu, vì chỉ dùng một seed, một ngày, và GPU không cho kết quả y hệt giữa hai lần chạy. Theo log, học lại cùng một cấu hình 72 giờ với cùng seed và cùng ngày cho AP 0,0146 rồi 0,0114, trong khi hai cấu hình đứng đầu chỉ chênh nhau 0,0003. Cấu hình được chọn vì vậy chưa chắc là tốt nhất trong bốn. Mạng chỉ đọc 8 giao dịch gần nhất trong mỗi danh sách của một tài khoản. Loại chủ tài khoản được đưa vào GNN dưới dạng một số từ 0 đến 5, không tách thành từng cột riêng. Mạng lớn hơn hoặc kiểu GNN khác thì chưa thử. [Chọn cấu hình 72 giờ](../reports/none_gnn_pilot.csv) · [Chọn cấu hình có thêm thông tin](../reports/none_gnn_both_pilot.csv)

## Hạn chế

- HI-Small và HI-Medium do cùng một bộ sinh dữ liệu mô phỏng với cùng chế độ tỷ lệ rửa tiền cao. N6 lặp lại các phép kiểm tra đã khóa trên một bộ mô phỏng khác. Kiểm tra trên dữ liệu ngân hàng thật vẫn còn bỏ ngỏ.
- HI-Medium đã dùng hết cho N6. Các giả thuyết mới cần dữ liệu kiểm tra độc lập.
- Phép thử biết chủ tài khoản trên mọi ngân hàng. Một ngân hàng thường chỉ biết chủ các tài khoản của mình.
- Kỳ chấm có năm ngày. Khoảng tin cậy lấy mẫu lại giao dịch hoặc vụ trong kỳ, nên chưa đo dao động giữa các kỳ khác.
- Ngưỡng 1.000 khoản là lựa chọn của nhóm nghiên cứu. Đổi ngưỡng có thể đổi thành phần của nhóm trả nhiều.
- Trong 15 tài khoản trả nhiều, hai tài khoản lớn nhất chiếm khoảng 60% số giao dịch ở cả hai bộ. AUC của nhóm này vì vậy chủ yếu nói về hai tài khoản đó.
- Bản sao hợp lệ chỉ cần trùng người gửi, người nhận, số tiền và hình thức. Thời điểm chuyển có thể khác nhau.
- Phép thử GNN chỉ chạy trên HI-Small, bộ đã dùng để phát triển, và chưa được kiểm tra lại trên bộ khác.
- Giới hạn phân biệt quan sát được chỉ áp dụng cho các cột và mô hình đã thử, gồm XGBoost và một kiểu GNN. Dữ liệu về nguồn tiền hoặc thông tin điều tra khác có thể đổi kết quả.

[Bài gốc của IBM](https://arxiv.org/html/2306.16424v3) · [Giao thức](tasks/none/README.md#giao-thức) · [Phạm vi của khoảng tin cậy](research.md#5-hạn-chế) · [Kết quả học riêng](../reports/none_within.csv)

## Ngân hàng thật rút ra điều gì?

Khi số lượt mở còn ít so với số vụ, thay đổi đơn giản nhất để thử là giới hạn mỗi tài khoản ở một giao dịch mỗi ngày trong danh sách điều tra. Trên HI-Medium, cách này chạm thêm 11–23% số vụ với ngân sách 20–100 lượt mỗi ngày. [Giới hạn theo tài khoản](../reports/none_final_cap_comparisons.csv)

Cái giá là có thể mở trúng ít giao dịch rửa tiền hơn, vì mỗi tài khoản chỉ còn một lượt. Ở 100 lượt mỗi ngày trên HI-Small, số giao dịch rửa tiền mở được giảm từ 480 xuống 381 trong 500 lượt. Trên HI-Medium, số này gần như không đổi, 492 và 491. Cách này cũng không hợp khi một tài khoản dính nhiều vụ trong cùng ngày, và mới được thử với danh sách xếp vào cuối ngày. [HI-Small](../reports/research_r2_policies.csv) · [HI-Medium](../reports/none_final_cap_policies.csv)

Lịch sử dài đáng thử khi có nhiều lượt mở. Kết quả cho thấy số vụ chạm được tăng ở ngân sách lớn, còn ở ngân sách thấp, phát hiện ngay ngày vụ bắt đầu giảm. Khi đánh giá trên dữ liệu của mình, ngân hàng cần đo cả hai kết quả. [So sánh số vụ](../reports/none_final_attempts.csv)
